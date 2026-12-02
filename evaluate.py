"""Score a base model, or base + LoRA adapter, on held-out splits.

  python evaluate.py --model Qwen/Qwen3-VL-4B-Instruct --data data/clocks --out runs/E0-base \
      --splits test_id,test_ood,shapes
  python evaluate.py --model ... --adapter runs/E1/checkpoint-best --out runs/E1/eval
Writes <out>/pred_<split>.jsonl and <out>/eval_summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from clocks import parse_time, score, summarize
from common import GenCollator, JsonlImageDataset, generate_batch, load_model_and_processor


def score_shapes(pred: str, answer: str) -> dict:
    import re
    m = re.search(r"\d+", pred or "")
    ok = bool(m) and int(m.group(0)) == int(answer)
    return {"parsed": bool(m), "exact": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="test_id,test_ood,test_ext,test_real,shapes,blank")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--image-side", type=int, default=448)
    ap.add_argument("--min-pixels", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, processor = load_model_and_processor(a.model, device, image_side=a.image_side,
                                                min_pixels=a.min_pixels or None, max_pixels=a.max_pixels or None)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    summary = {"model": a.model, "adapter": a.adapter, "splits": {}}
    for split in [s for s in a.splits.split(",") if s]:
        if not (Path(a.data) / f"{split}.jsonl").exists():
            print("skip missing split", split)
            continue
        ds = JsonlImageDataset(a.data, split, limit=a.limit or None)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, collate_fn=GenCollator(processor), num_workers=2)
        rows, t0 = [], time.time()
        for enc in loader:
            for r in generate_batch(model, processor, enc):
                if split == "shapes":
                    s = score_shapes(r["pred"], r["answer"])
                elif split == "blank":
                    s = {"says_a_time": parse_time(r["pred"]) is not None}
                else:
                    s = score(r["pred"], r["answer"])
                rows.append(dict(r, **s))
        with (out / f"pred_{split}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if split == "shapes":
            st = {"n": len(rows), "exact": round(sum(r["exact"] for r in rows) / max(1, len(rows)), 4),
                  "parsed": round(sum(r["parsed"] for r in rows) / max(1, len(rows)), 4)}
        elif split == "blank":
            st = {"n": len(rows), "says_a_time": round(sum(r["says_a_time"] for r in rows) / max(1, len(rows)), 4)}
        else:
            st = summarize(rows)
        st["sec"] = round(time.time() - t0, 1)
        summary["splits"][split] = st
        print(split, json.dumps(st), flush=True)
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
