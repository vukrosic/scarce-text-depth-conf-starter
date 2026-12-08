"""Write grid.jsonl: the width-32 cells at 1 and 16 epochs for 1, 2 and 4 layers (4 layers at 16 epochs only), each at its best tested
learning rate, with the loss measured on the server as expected_val_loss.

    python3 analysis/write_grid.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "new.jsonl"))]
rows = [r for r in rows if r.get("val_loss") is not None]
out = []
for U in (65536, 4096):
    for L in (1, 2, 4):
        cell = [r for r in rows if r["config"]["layers"] == L and r["config"]["unique_tokens"] == U]
        if not cell or (L == 4 and U == 65536):   # 11 s on the server: over the 10 s grid limit
            continue
        r = min(cell, key=lambda r: r["val_loss"])
        c = r["config"]
        args = {"data": "fineweb_v1024", "d": c["d"], "layers": L, "heads": c["heads"], "seq": c["seq"],
                "batch": c["batch"], "steps": c["steps"], "lr": c["lr"], "unique_tokens": U,
                "eval_tokens": c["eval_tokens"]}
        out.append({"tag": f"grid_d32_L{L}_U{U}", "args": args, "expected_val_loss": round(r["val_loss"], 5),
                    "src": "runs/new.jsonl " + r["tag"], "wall_s": round(r["seconds"], 1)})
with open(os.path.join(ROOT, "grid.jsonl"), "w") as f:
    for g in out:
        f.write(json.dumps(g) + "\n")
print(len(out), "grid rows", [(g["tag"], g["expected_val_loss"], g["wall_s"]) for g in out])
