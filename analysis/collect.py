"""Collect the reused runs of this study from the other packs' run files into runs/index_rows.jsonl.

    python3 analysis/collect.py

Setting A (reused): width 64, 1/2/3/6 layers, 488 steps of 16 x 128 tokens, unique tokens 25k-1M,
plus the 3-layer width sweep (widths 16-192) used for the fixed-parameter comparison.
All rows: FineWeb-Edu BPE 1,024, heads = width/16, QK-norm, cosine schedule, no weight decay,
one shared learning rate (no separate embedding or head rate), no window shift.
"""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS = os.path.dirname(ROOT)


def keep(c):
    return (isinstance(c, dict) and c.get("steps") == 488 and c.get("seq") == 128 and c.get("batch") == 16
            and "v1024" in str(c.get("data")) and not c.get("emb_lr") and not c.get("head_lr")
            and not c.get("repeat_shift") and not c.get("unique_offset") and (c.get("wd") or 0) == 0
            and c.get("sched", "cos") == "cos" and c.get("qk_norm", 1) == 1 and c.get("unique_tokens")
            and abs(c.get("ff_mult", 8 / 3) - 8 / 3) < 1e-6 and (c.get("min_lr_frac") or 0) == 0
            and c.get("warmup", 0.05) == 0.05 and (c.get("res_alpha") or 0) == 0
            and c.get("heads") == max(1, c.get("d", 0) // 16)
            and (c.get("d") == 64 or c.get("layers") == 3))


out, seen = [], set()
for f in sorted(glob.glob(os.path.join(PAPERS, "*-starter", "runs", "**", "*.jsonl"), recursive=True)):
    if "/scarce-text-depth-starter/" in f:
        continue
    for i, l in enumerate(open(f, errors="replace"), 1):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if not isinstance(r, dict) or r.get("val_loss") is None or r.get("diverged"):
            continue
        c = r.get("config")
        if not keep(c):
            continue
        key = (c["d"], c["layers"], c["unique_tokens"], round(c["lr"], 6))
        if key in seen:
            continue
        seen.add(key)
        out.append({"setting": "A", "d": c["d"], "layers": c["layers"], "unique_tokens": c["unique_tokens"],
                    "steps": 488, "tokens_seen": 488 * 16 * 128, "lr": c["lr"], "val_loss": r["val_loss"],
                    "train_loss": r.get("train_loss"), "params": r.get("params"), "nonemb_params": r.get("nonemb_params"),
                    "src": os.path.relpath(f, PAPERS) + f":{i}", "config": c})
with open(os.path.join(ROOT, "runs", "index_rows.jsonl"), "w") as fo:
    for r in out:
        fo.write(json.dumps(r) + "\n")
print(len(out), "reused rows")
