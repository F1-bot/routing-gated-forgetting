"""Optional run-time fallback for torch._grouped_mm on ROCm builds where the native op is unavailable.

Active only when RGF_GROUPED_MM_FALLBACK=1 (set by probe_rocm.py when the native op fails its check). It replaces
torch._grouped_mm(mat_a, mat_b, offs=...) for the 2-D x 3-D case the upstream code uses (nestor/backbones/
grouped_mm.py, segment_mm) by the same per-segment loop the upstream code itself runs on CPU: rows
[offs[i-1], offs[i]) of mat_a times mat_b[i], concatenated. Every product is an ordinary GEMM with fp32 accumulation,
so values agree with the grouped kernel up to tiling round-off; gradients flow through autograd as usual. The loop
reads offs on the host (one device-to-host sync per call), which costs speed, not accuracy.

Any other call signature goes to the original op. Without the environment variable this file only chains to the
next sitecustomize on sys.path and does nothing else.
"""
import os
import sys


def _chain():
    here = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
    for p in list(sys.path):
        try:
            if not p or os.path.normcase(os.path.abspath(p)) == here:
                continue
            f = os.path.join(p, "sitecustomize.py")
            if os.path.isfile(f):
                import importlib.util as u
                spec = u.spec_from_file_location("_sitecustomize_chained", f)
                mod = u.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return f
        except Exception:
            pass
    return None


_CHAINED = _chain()

if os.environ.get("RGF_GROUPED_MM_FALLBACK") == "1":
    import torch

    _orig_grouped_mm = getattr(torch, "_grouped_mm", None)

    def _grouped_mm_segment_loop(mat_a, mat_b, offs=None, bias=None, out_dtype=None):
        if offs is None or bias is not None or mat_a.dim() != 2 or mat_b.dim() != 3:
            if _orig_grouped_mm is None:
                raise RuntimeError("grouped_mm fallback: unsupported call signature and no native op")
            return _orig_grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        ends = offs.tolist()
        starts = [0] + ends[:-1]
        parts = [mat_a[s:e] @ mat_b[i] for i, (s, e) in enumerate(zip(starts, ends))]
        out = torch.cat(parts, dim=0) if parts else mat_a.new_zeros((0, mat_b.shape[-1]))
        if ends and ends[-1] < mat_a.shape[0]:
            out = torch.cat([out, out.new_zeros((mat_a.shape[0] - ends[-1], out.shape[-1]))], dim=0)
        return out.to(out_dtype) if out_dtype is not None else out

    _grouped_mm_segment_loop._rgf_fallback = True
    torch._grouped_mm = _grouped_mm_segment_loop
    if os.environ.get("RGF_QUIET_SITE") != "1":
        print("[sitecustomize] torch._grouped_mm replaced by the exact segment loop (RGF_GROUPED_MM_FALLBACK=1)",
              file=sys.stderr, flush=True)


# Thread cap for tiktoken (same logic as the project's rebuild/threadcap/sitecustomize.py): when TIKTOKEN_NUM_THREADS
# is set, Encoding.encode_ordinary_batch uses exactly that many threads. Token ids do not depend on the pool size.
_n = os.environ.get("TIKTOKEN_NUM_THREADS")
if _n:
    try:
        import tiktoken.core as _core

        _k = max(1, int(_n))
        _orig_batch = _core.Encoding.encode_ordinary_batch

        def _encode_ordinary_batch(self, text, *, num_threads=8):
            return _orig_batch(self, text, num_threads=_k)

        _encode_ordinary_batch._threadcap = _k
        _core.Encoding.encode_ordinary_batch = _encode_ordinary_batch
    except Exception:
        pass
