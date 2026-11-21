"""Per-window held-out cross-entropy of a checkpoint (exploratory MI300X extension, outside the registered study).

eval_ckpt.py with one value per window and nothing else changed: the same model rebuild
(nestor.eval.checkpoint.load_experiment_checkpoint, run_exp.SPEED_STACK defaults, NESTOR_COMPILE=0), the same windows
(DclmTokenDataset non-overlapping windows, the first ceil(max_tokens / (block - 1)) of them; with --first-per-doc the
first `block` tokens of the first `docs` documents of at least `block` tokens), batch size 1, the same fp32 forward
and the same shifted token-sum cross-entropy, accumulated in the same order. sys.path is set as for eval_ckpt.py
(repo first, then the code tree), so the same modules are imported.

  python tools_mi300x/eval_windows.py <experiment> <checkpoint.pt> <val.bin> --out OUT.json [--block 4096]
         [--max-tokens N] [--first-per-doc] [--docs 200] [--tag NAME=VALUE ...]

OUT.json (one JSON line, written to OUT.json.tmp and renamed) holds the fields of eval_ckpt.py's RESULT line plus
  window_start    first token offset of each window in val.bin
  window_doc      document ordinal of each window in val.bin (--first-per-doc only, else null)
  window_tokens   predicted tokens of each window (block - 1)
  window_ce_sum   summed cross-entropy of each window (the float of the fp32 reduction that eval_ckpt.py adds up)
  window_ce       window_ce_sum / window_tokens
  ce              sum(window_ce_sum) / sum(window_tokens), accumulated as in eval_ckpt.py
  ce_window_mean  mean of window_ce (equal to ce when all windows have the same length)
Prints one line: RESULT {json without the per-window arrays}.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the code tree (this file is in tools_mi300x/)
if sys.path and os.path.abspath(sys.path[0] or ".") == os.path.dirname(os.path.abspath(__file__)):
    sys.path[0] = HERE                              # as for `python eval_ckpt.py`: the script dir is the code tree
else:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repo"))

ENV_KEYS = ("DCLM_BLOCK_SIZE", "DCLM_ROPE_BASE", "DCLM_DATA_PATH", "DCLM_INIT_CHECKPOINT", "DCLM_RUN_SUFFIX",
            "NESTOR_GATHERED_CAP_BUCKET", "NESTOR_PROJECT_ROOT", "DCLM_NUM_WORKERS")


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment"); ap.add_argument("checkpoint"); ap.add_argument("val_bin")
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=15_000_000)
    ap.add_argument("--first-per-doc", action="store_true")
    ap.add_argument("--docs", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", action="append", default=[], help="NAME=VALUE copied into the output")
    args = ap.parse_args()
    import run_exp
    for k, v in run_exp.SPEED_STACK.items():
        os.environ.setdefault(k, v)
    os.environ["NESTOR_COMPILE"] = "0"
    os.environ.setdefault("DCLM_BLOCK_SIZE", str(args.block))
    os.environ.setdefault("DCLM_DATA_PATH", args.val_bin)
    import numpy as np, torch
    import compat; compat.install()
    import nestor.experiments.pretrain  # noqa: F401
    from nestor.eval.checkpoint import load_experiment_checkpoint
    model, info = load_experiment_checkpoint(args.experiment, Path(args.checkpoint), device="cuda")
    assert not info["missing"], f"missing keys: {info['missing'][:5]}"
    model.eval()
    if args.first_per_doc:
        from nestor.data.token_documents import open_token_bin
        toks, eot = open_token_bin(Path(args.val_bin))
        ends = np.flatnonzero(np.asarray(toks) == eot)
        starts = np.concatenate([[0], ends[:-1] + 1])
        keep = [(i, s, e) for i, (s, e) in enumerate(zip(starts, ends)) if e - s >= args.block][: args.docs]
        windows = [np.asarray(toks[s: s + args.block], dtype=np.int64) for i, s, e in keep]
        w_start = [int(s) for i, s, e in keep]
        w_doc = [int(i) for i, s, e in keep]
    else:
        from nestor.configs.data import DclmDatasetConfig
        from nestor.data.datasets import DclmTokenDataset
        ds = DclmTokenDataset(DclmDatasetConfig(data_path=Path(args.val_bin), block_size=args.block))
        n = min(len(ds), -(-args.max_tokens // (args.block - 1)))
        windows = [ds[i][0] for i in range(n)]
        w_start = [i * ds.block_size for i in range(n)]
        w_doc = None
    total, count, t0 = 0.0, 0, time.time()
    w_sum, w_tok = [], []
    with torch.no_grad():
        for w in windows:
            x = torch.as_tensor(w).long().view(1, -1).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                logits = model(x).pred
            lg = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
            tg = x[:, 1:].reshape(-1)
            s = float(torch.nn.functional.cross_entropy(lg, tg, reduction="sum"))
            total += s
            count += int(tg.numel())
            w_sum.append(s)
            w_tok.append(int(tg.numel()))
            if not args.first_per_doc and count >= args.max_tokens:
                break
    secs = round(time.time() - t0, 1)
    nw = len(w_sum)
    w_ce = [a / b for a, b in zip(w_sum, w_tok)]
    res = {"experiment": args.experiment, "checkpoint": str(args.checkpoint), "val_bin": os.path.basename(args.val_bin),
           "block": args.block, "first_per_doc": args.first_per_doc, "windows": len(windows), "windows_evaluated": nw,
           "tokens": count, "ce": total / max(count, 1), "ce_window_mean": math.fsum(w_ce) / max(nw, 1),
           "step": info.get("step"), "seconds": secs, "precision": "fp32", "docs": args.docs if args.first_per_doc else None,
           "max_tokens": None if args.first_per_doc else args.max_tokens}
    res.update(checkpoint_bytes=os.path.getsize(args.checkpoint), checkpoint_sha256=sha256_file(args.checkpoint),
               val_bin_path=os.path.abspath(args.val_bin), val_bin_bytes=os.path.getsize(args.val_bin),
               env={k: os.environ.get(k) for k in ENV_KEYS},
               speed_stack={k: os.environ.get(k) for k in sorted(run_exp.SPEED_STACK)},
               torch=torch.__version__, device=torch.cuda.get_device_name(0),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), evaluator="eval_windows.py")
    for t in args.tag:
        k, _, v = t.partition("=")
        res[k] = v
    full = dict(res, window_start=w_start[:nw], window_doc=None if w_doc is None else w_doc[:nw], window_tokens=w_tok,
                window_ce_sum=w_sum, window_ce=w_ce)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(full) + "\n")
    os.replace(tmp, args.out)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
