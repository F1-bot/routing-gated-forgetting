"""Platform probes for the MI300X droplet (ROCm). Each probe runs in its own subprocess with a timeout, so a
crash in one kernel cannot take the others down. Writes a JSON record and a flags file that the stage scripts source.

  python probe_rocm.py --code CODE_DIR --out probe.json --flags-out flags.env [--pytest] [--pytest-timeout 900]

Probes: env (versions, device), fp32 GEMM precision (TF32/XF32 detection), SDPA (fp32 and bf16, head_dim 30 through
the project's head-padding shim, explicit backends), varlen_attn (causal through the project's keyword shim, forward
and backward against per-segment SDPA), torch._grouped_mm (forward and backward against a segment loop, timing),
torch.compile (small module, forward and backward). With --pytest also the upstream GPU tests of every fast path.

Flag policy (only exact reformulations are switched; layout flags are never changed):
  * grouped GEMM native ok -> RGF_GROUPED_MM_FALLBACK=0; native fails but the segment loop is exact -> 1 (sitecustomize);
  * a fast path whose upstream test file fails or errors -> its NESTOR_* flag is set to 0 (eager reference path);
  * NESTOR_STACKED_EXPERT_BANKS / NESTOR_DENSE_NO_ROUTER fix the parameter layout of the checkpoints: if their tests
    fail the record says STOP (no flag change can repair a layout mismatch);
  * torch.compile fails -> NESTOR_COMPILE=0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------------------------- single probes
def p_env():
    import platform
    import torch
    r = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
         "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda,
         "cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        r.update(device=torch.cuda.get_device_name(0), total_memory_gib=round(pr.total_memory / 2**30, 2),
                 gcn_arch=getattr(pr, "gcnArchName", None), multi_processor_count=pr.multi_processor_count)
    for mod in ("triton", "numpy", "tiktoken", "jaxtyping", "zstandard", "wandb", "requests", "pytest"):
        try:
            m = __import__(mod)
            r[mod] = getattr(m, "__version__", "present")
        except Exception as e:  # noqa: BLE001
            r[mod] = f"MISSING ({type(e).__name__})"
    r["allow_tf32_default"] = bool(torch.backends.cuda.matmul.allow_tf32)
    r["float32_matmul_precision_default"] = torch.get_float32_matmul_precision()
    r["env"] = {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "PYTORCH_HIP_ALLOC_CONF",
                                               "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "HIPBLASLT_ALLOW_TF32",
                                               "TORCH_BLAS_PREFER_HIPBLASLT")}
    return r


def p_fp32_matmul():
    import torch
    torch.manual_seed(0)
    a = torch.randn(2048, 480, device="cuda", dtype=torch.float64)
    b = torch.randn(480, 4096, device="cuda", dtype=torch.float64)
    ref = a @ b
    out = {}
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        c = (a.float() @ b.float()).double()
        out[f"allow_tf32={tf32}"] = float(((c - ref).abs().max() / ref.abs().max()).item())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    out["tf32_changes_fp32_gemm"] = out["allow_tf32=True"] > 10 * max(out["allow_tf32=False"], 1e-12)
    return out


def p_sdpa():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.environ["RGF_CODE"])
    import compat
    torch.manual_seed(0)
    res = {}
    B, H, S, D = 2, 16, 1024, 30
    q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float64) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / D)
    for dt in (torch.float32, torch.bfloat16):
        out = compat.sdpa_headpad(q.to(dt), k.to(dt), v.to(dt), is_causal=True, scale=1.0 / D).double()
        res[f"headpad_{str(dt).split('.')[-1]}_max_abs_err"] = float((out - ref).abs().max().item())
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        qp, kp, vp = (F.pad(t.to(torch.bfloat16), (0, 2)) for t in (q, k, v))
        for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
            be = getattr(SDPBackend, name, None)
            if be is None:
                res[f"backend_{name}"] = "absent"
                continue
            try:
                with sdpa_kernel([be]):
                    o = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True, scale=1.0 / D)[..., :D].double()
                res[f"backend_{name}"] = f"ok max_abs_err {float((o - ref).abs().max().item()):.3g}"
            except Exception as e:  # noqa: BLE001
                res[f"backend_{name}"] = f"unavailable: {type(e).__name__}: {str(e)[:120]}"
        q32, k32, v32 = (F.pad(t.float(), (0, 2)) for t in (q, k, v))
        for name in ("EFFICIENT_ATTENTION", "MATH"):
            be = getattr(SDPBackend, name, None)
            try:
                with sdpa_kernel([be]):
                    o = F.scaled_dot_product_attention(q32, k32, v32, is_causal=True, scale=1.0 / D)[..., :D].double()
                res[f"fp32_backend_{name}"] = f"ok max_abs_err {float((o - ref).abs().max().item()):.3g}"
            except Exception as e:  # noqa: BLE001
                res[f"fp32_backend_{name}"] = f"unavailable: {type(e).__name__}: {str(e)[:120]}"
    except Exception as e:  # noqa: BLE001
        res["backend_probe_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res


def p_varlen():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.environ["RGF_CODE"])
    import compat
    res = {}
    try:
        err, err_nc = compat.self_test()          # the project's own check (H=4, D=64, bf16, causal)
        res["compat_self_test_causal_err"] = err
        res["compat_self_test_noncausal_err"] = err_nc
    except Exception as e:  # noqa: BLE001
        res["compat_self_test_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return res
    torch.manual_seed(1)
    H, D = 5, 32                                   # head_dim 30 padded to 32, as the packed path does
    lens = [37, 128, 5, 300, 1]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device="cuda", dtype=torch.int32)
    N = int(cu[-1])
    q, k, v = (torch.randn(N, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    out = compat.varlen_attn_compat(q, k, v, cu, cu, max(lens), max(lens), is_causal=True)
    g = torch.randn_like(out)
    (out * g).sum().backward()
    grads = [t.grad.detach().clone() for t in (q, k, v)]
    q2, k2, v2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref = []
    for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
        ref.append(F.scaled_dot_product_attention(q2[a:b].transpose(0, 1)[None].float(), k2[a:b].transpose(0, 1)[None].float(),
                                                  v2[a:b].transpose(0, 1)[None].float(), is_causal=True)[0].transpose(0, 1))
    ref = torch.cat(ref)
    (ref * g.float()).sum().backward()
    res["varlen_d32_fwd_max_abs_err"] = float((out.float() - ref).abs().max().item())
    res["varlen_d32_grad_max_abs_err"] = [float((ga.float() - t.grad.float()).abs().max().item()) for ga, t in zip(grads, (q2, k2, v2))]
    res["ok"] = res["varlen_d32_fwd_max_abs_err"] < 2e-2 and max(res["varlen_d32_grad_max_abs_err"]) < 5e-2
    return res


def p_grouped_mm():
    import torch
    res = {"has_grouped_mm": hasattr(torch, "_grouped_mm")}
    torch.manual_seed(2)
    E, d_in, d_out = 24, 480, 1280
    sizes = [16 * int(x) for x in torch.randint(0, 40, (E,))]
    offs = torch.tensor(sizes, device="cuda").cumsum(0).to(torch.int32)
    rows = int(offs[-1])
    a = torch.randn(rows, d_in, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(E, d_in, d_out, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def loop(a_, b_):
        bounds = [0] + offs.tolist()
        return torch.cat([a_[bounds[i]:bounds[i + 1]] @ b_[i] for i in range(E)], 0)

    ref = loop(a, b)
    g = torch.randn_like(ref)
    (ref.float() * g.float()).sum().backward()
    ga_ref, gb_ref = a.grad.clone(), b.grad.clone()
    a.grad = None
    b.grad = None
    try:
        out = torch._grouped_mm(a, b, offs=offs)
        (out.float() * g.float()).sum().backward()
        res["native_fwd_max_abs_err"] = float((out.float() - ref.float()).abs().max().item())
        res["native_grad_a_max_abs_err"] = float((a.grad.float() - ga_ref.float()).abs().max().item())
        res["native_grad_b_max_abs_err"] = float((b.grad.float() - gb_ref.float()).abs().max().item())
        scale = float(ref.float().abs().max().item())
        res["native_ok"] = res["native_fwd_max_abs_err"] <= 2e-2 * scale
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            torch._grouped_mm(a.detach(), b.detach(), offs=offs)
        torch.cuda.synchronize()
        res["native_ms"] = round((time.time() - t0) / 20 * 1e3, 3)
    except Exception as e:  # noqa: BLE001
        res["native_ok"] = False
        res["native_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        loop(a.detach(), b.detach())
    torch.cuda.synchronize()
    res["loop_ms"] = round((time.time() - t0) / 20 * 1e3, 3)
    return res


def p_compile():
    import torch
    t0 = time.time()
    m = torch.nn.Sequential(torch.nn.Linear(480, 1920), torch.nn.GELU(), torch.nn.Linear(1920, 480)).cuda()
    cm = torch.compile(m)
    x = torch.randn(64, 480, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = cm(x)
    y.float().sum().backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y2 = m(x)
    err = float((y.float() - y2.float()).abs().max().item())
    return {"ok": err < 5e-2, "max_abs_err_vs_eager": err, "seconds": round(time.time() - t0, 1)}


PROBES = {"env": p_env, "fp32_matmul": p_fp32_matmul, "sdpa": p_sdpa, "varlen": p_varlen,
          "grouped_mm": p_grouped_mm, "compile": p_compile}

# upstream GPU test files and the flag each one guards (None = general check, layout = must pass)
PYTEST_FILES = {
    "tests/test_stacked_expert_banks.py": "layout:NESTOR_STACKED_EXPERT_BANKS",
    "tests/test_native_stacked_banks.py": "layout:NESTOR_STACKED_EXPERT_BANKS",
    "tests/test_triton_index_build.py": "NESTOR_TRITON_INDEX_BUILD",
    "tests/test_triton_expert_dispatch.py": "NESTOR_TRITON_EXPERT_DISPATCH",
    "tests/test_triton_packed_attn.py": "NESTOR_TRITON_PACKED_ATTN",
    "tests/test_varlen_gathered.py": "NESTOR_GATHERED_VARLEN",
    "tests/test_packed_varlen_layer.py": "NESTOR_ATTN_PACKED_VARLEN",
    "tests/test_packed_column_attention.py": "NESTOR_ATTN_PACKED_VARLEN",
    "tests/test_gathered_causal_flash.py": "NESTOR_GATHERED_CAUSAL_FLASH",
    "tests/test_grouped_mm_fused_gate.py": "NESTOR_GROUPED_MM_FUSED_GATE",
    "tests/test_expert_pools.py": None,
    "tests/test_fused_head_ce.py": "NESTOR_FUSED_HEAD_CE",
    "tests/test_chunked_ce.py": None,
    "tests/test_batched_router.py": "NESTOR_BATCHED_ROUTERS",
    "tests/test_column_slot_updates.py": "NESTOR_COLUMN_SLOT_UPDATES",
    "tests/test_dense_tail_attention.py": "NESTOR_DENSE_TAIL_ATTN",
    "tests/test_attention_dispatch.py": None,
    "tests/test_capacity_bucketing.py": None,
    "tests/test_attention_head_split.py": None,
}


def run_one(name: str) -> None:
    t0 = time.time()
    try:
        res = PROBES[name]()
        res["probe_seconds"] = round(time.time() - t0, 1)
        print("PROBE " + json.dumps(res, default=str), flush=True)
    except Exception as e:  # noqa: BLE001
        print("PROBE " + json.dumps({"error": f"{type(e).__name__}: {str(e)[:500]}"}), flush=True)


def run_pytest(code: str, timeout: int, logdir: str) -> dict:
    repo = os.path.join(code, "repo")
    out = {}
    env = dict(os.environ, PYTHONPATH=repo, PYTHONDONTWRITEBYTECODE="1")
    for f, flag in PYTEST_FILES.items():
        if not os.path.exists(os.path.join(repo, f)):
            out[f] = {"status": "absent", "flag": flag}
            continue
        log = os.path.join(logdir, "pytest_" + os.path.basename(f).replace(".py", ".log"))
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f], cwd=repo, env=env,
                               capture_output=True, text=True, timeout=timeout)
            txt = p.stdout + "\n" + p.stderr
            rc = p.returncode
        except subprocess.TimeoutExpired as e:
            txt = (e.stdout or "") if isinstance(e.stdout, str) else ""
            rc = "timeout"
        with open(log, "w", encoding="utf-8") as fh:
            fh.write(txt)
        tail = [ln for ln in txt.strip().splitlines() if ln.strip()][-1:] or [""]
        status = "passed" if rc == 0 else ("no_tests" if rc == 5 else ("timeout" if rc == "timeout" else "failed"))
        out[f] = {"status": status, "rc": rc, "flag": flag, "summary": tail[0][:200], "seconds": round(time.time() - t0, 1)}
        print(f"[probe] pytest {f}: {status} ({out[f]['summary']})", flush=True)
    return out


def decide(rec: dict) -> tuple[dict, list, str]:
    flags, notes, verdict = {}, [], "GO"
    gm = rec["probes"].get("grouped_mm", {})
    if gm.get("native_ok"):
        flags["RGF_GROUPED_MM_FALLBACK"] = "0"
    elif "loop_ms" in gm:
        flags["RGF_GROUPED_MM_FALLBACK"] = "1"
        notes.append("torch._grouped_mm unusable on this build; exact segment-loop replacement installed via sitecustomize")
    else:
        verdict = "STOP"
        notes.append("grouped GEMM probe failed entirely")
    cp = rec["probes"].get("compile", {})
    flags["NESTOR_COMPILE"] = "1" if cp.get("ok") else "0"
    if not cp.get("ok"):
        notes.append("torch.compile probe failed: eager mode (slower, same numerics)")
    vl = rec["probes"].get("varlen", {})
    flags["RGF_VARLEN_OK"] = "1" if vl.get("ok") else "0"
    pt = rec.get("pytest") or {}
    failed_flags = sorted({v["flag"] for v in pt.values() if v.get("status") in ("failed", "timeout") and v.get("flag")})
    for fl in failed_flags:
        if fl.startswith("layout:"):
            verdict = "STOP"
            notes.append(f"layout test failed ({fl}): checkpoints cannot be trusted on this build")
        else:
            flags[fl] = "0"
            notes.append(f"upstream test for {fl} failed: flag set to 0 (exact eager reference path)")
    if flags.get("NESTOR_GATHERED_VARLEN") == "0" or flags.get("NESTOR_ATTN_PACKED_VARLEN") == "0" or not vl.get("ok"):
        flags["RGF_VARLEN_OK"] = "0"
    if pt and not failed_flags and vl.get("ok"):
        notes.append("all upstream fast-path tests passed")
    if not pt:
        notes.append("upstream tests not run (--pytest not given)")
    env = rec["probes"].get("env", {})
    if not env.get("cuda_available"):
        verdict = "STOP"
        notes.append("no GPU visible to torch")
    return flags, notes, verdict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None)
    ap.add_argument("--code", default=os.environ.get("RGF_CODE", os.path.dirname(HERE)))
    ap.add_argument("--out", default="probe.json")
    ap.add_argument("--flags-out", default="flags.env")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--pytest", action="store_true")
    ap.add_argument("--pytest-timeout", type=int, default=900)
    ap.add_argument("--logdir", default=None)
    a = ap.parse_args()
    if a.one:
        run_one(a.one)
        return 0
    os.environ["RGF_CODE"] = os.path.abspath(a.code)
    logdir = a.logdir or os.path.dirname(os.path.abspath(a.out))
    os.makedirs(logdir, exist_ok=True)
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "probes": {}}
    for name in PROBES:
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", name], capture_output=True, text=True,
                               timeout=a.timeout, env=dict(os.environ))
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE ")]
            rec["probes"][name] = json.loads(line[-1][6:]) if line else {"error": f"rc={p.returncode}", "stderr": p.stderr[-800:]}
        except subprocess.TimeoutExpired:
            rec["probes"][name] = {"error": f"timeout after {a.timeout}s"}
        print(f"[probe] {name}: {json.dumps(rec['probes'][name], default=str)[:300]} ({time.time() - t0:.0f}s)", flush=True)
    if a.pytest:
        rec["pytest"] = run_pytest(a.code, a.pytest_timeout, logdir)
    flags, notes, verdict = decide(rec)
    rec.update(flags=flags, notes=notes, verdict=verdict)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=str)
    with open(a.flags_out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# platform flags chosen by probe_rocm.py at {rec['utc']} (verdict {verdict})\n")
        for k, v in sorted(flags.items()):
            fh.write(f"export {k}={v}\n")
    print(f"[probe] verdict {verdict}; flags {flags}; notes {notes}", flush=True)
    return 0 if verdict == "GO" else 3


if __name__ == "__main__":
    sys.exit(main())
