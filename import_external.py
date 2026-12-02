"""Bring two outside clock datasets into our jsonl format (only for training/eval on our own GPU; not redistributed).

  real/  TickTockVQA (CVPR 2026 Findings, arXiv 2603.08011): real photos of analog clocks from COCO, OpenImages,
         CC12M, ... -> train_real.jsonl, val_real.jsonl (held out from its train split), test_real.jsonl (sample of its test split)
  ext/   migonsa/analog_clocks_combinations_for_finetuning (arXiv 2505.10862): synthetic clocks drawn by a
         different generator (base / distorted / modified_hands) -> test_ext.jsonl (never trained on)
Then writes train_mix.jsonl / val_mix.jsonl = our synthetic + real.

  python import_external.py --data data --ticktock-train 'dl/ticktock/train-*.parquet' \
      --ticktock-test 'dl/ticktock/test-0000[01]-*.parquet' --ext 'dl/ext/test-00000-*.parquet'
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from clocks import QUESTION


def _ext(b: bytes) -> str:
    return ".png" if b[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"


def norm_label(h, m) -> str | None:
    if h is None or m is None:
        return None
    h, m = int(h), int(m)
    if not (0 <= m <= 59):
        return None
    h = h % 12
    return f"{12 if h == 0 else h:02d}:{m:02d}"


def read_rows(pattern: str, columns: list[str]):
    for path in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=columns)
            for row in tbl.to_pylist():
                yield row


def write_rows(data: Path, sub: str, name: str, rows: list[dict]):
    d = data / sub / name
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for i, r in enumerate(rows):
        b = r.pop("_bytes")
        rel = f"{sub}/{name}/{i:06d}{_ext(b)}"
        (data / rel).write_bytes(b)
        out.append({"image": rel, "question": QUESTION, "answer": r["answer"], "meta": r["meta"]})
    p = data / f"{name}.jsonl"
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    return out, hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ticktock-train", required=True)
    ap.add_argument("--ticktock-test", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--n-val-real", type=int, default=300)
    ap.add_argument("--n-test-real", type=int, default=600)
    ap.add_argument("--n-test-ext", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()
    data = Path(a.data)
    rng = random.Random(a.seed)
    stats = {}

    cols = ["image", "hour", "minute", "source", "clock_type", "environment", "image_hash"]

    def tt_rows(pattern):
        rows = []
        for r in read_rows(pattern, cols):
            lab = norm_label(r["hour"], r["minute"])
            img = r["image"] or {}
            if lab is None or not img.get("bytes"):
                continue
            rows.append({"_bytes": img["bytes"], "answer": lab, "_hash": r.get("image_hash"),
                         "meta": {"source": r.get("source"), "clock_type": r.get("clock_type"),
                                  "environment": r.get("environment")}})
        return rows

    train_all = tt_rows(a.ticktock_train)
    test_all = tt_rows(a.ticktock_test)
    train_hashes = {r["_hash"] for r in train_all if r["_hash"]}
    before = len(test_all)
    test_all = [r for r in test_all if not r["_hash"] or r["_hash"] not in train_hashes]
    stats["ticktock_test_dropped_as_dup_of_train"] = before - len(test_all)
    rng.shuffle(train_all)
    val_real, train_real = train_all[:a.n_val_real], train_all[a.n_val_real:]
    test_real = rng.sample(test_all, min(a.n_test_real, len(test_all)))
    for r in train_real + val_real + test_real:
        r.pop("_hash", None)
    for name, rows in (("train_real", train_real), ("val_real", val_real), ("test_real", test_real)):
        src = Counter(r["meta"]["source"] for r in rows)
        out, sha = write_rows(data, "real", name, rows)
        stats[name] = {"n": len(out), "sha256": sha, "sources": dict(src)}
        print(name, json.dumps(stats[name]))

    ext = []
    for r in read_rows(a.ext, ["type", "answer", "image"]):
        hh, mm = (r["answer"] or "").split(":")[:2]
        img = r["image"] or {}
        if img.get("bytes"):
            ext.append({"_bytes": img["bytes"], "answer": norm_label(hh, mm),
                        "meta": {"type": r["type"], "orig_answer": r["answer"]}})
    by_type = {}
    for r in ext:
        by_type.setdefault(r["meta"]["type"], []).append(r)
    per = a.n_test_ext // max(1, len(by_type))
    test_ext = [x for t in sorted(by_type) for x in rng.sample(by_type[t], min(per, len(by_type[t])))]
    out, sha = write_rows(data, "ext", "test_ext", test_ext)
    stats["test_ext"] = {"n": len(out), "sha256": sha, "types": dict(Counter(r["meta"]["type"] for r in out))}
    print("test_ext", json.dumps(stats["test_ext"]))

    # mixes: our synthetic + real photos
    def load(name):
        p = data / f"{name}.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    mix_train = load("train_syn") + load("train_real")
    rng.shuffle(mix_train)
    (data / "train_mix.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in mix_train))
    mix_val = load("val_syn") + load("val_real")
    (data / "val_mix.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in mix_val))
    stats["train_mix"] = len(mix_train)
    stats["val_mix"] = len(mix_val)
    # + negatives ("No clock"), one change on top of mix
    neg_train = mix_train + load("train_neg")
    rng.shuffle(neg_train)
    (data / "train_mixneg.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in neg_train))
    neg_val = mix_val + load("val_neg")
    (data / "val_mixneg.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in neg_val))
    stats["train_mixneg"] = len(neg_train)
    stats["val_mixneg"] = len(neg_val)
    (data / "stats_external.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}))


if __name__ == "__main__":
    main()
