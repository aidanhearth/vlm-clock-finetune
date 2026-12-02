"""Write the clock dataset (+ an untrained 'forgetting check' set) to disk.

Output layout (all under --out):
  clocks/<split>/<idx>.png
  <split>.jsonl      {"image": "clocks/<split>/<idx>.png", "question": ..., "answer": ..., "meta": {...}}
  stats_clocks.json  counts, label coverage, style mix, sha256 of every jsonl

Splits
  train_syn  ID styles, question phrasing varies
  val_syn    ID styles, fixed question (used only for checkpoint selection)
  test_id  ID styles, fixed question, never used for any choice
  test_ood held-out styles (roman numerals, arrow/skeleton hands, new palettes, more tilt)
  shapes   'how many <colour> shapes' -- never trained on; checks the model did not forget general skills
  blank    flat colour / noise, no clock -- does the model still invent a time? (image-agnostic prior probe)
  train_neg / val_neg  no-clock images (shapes / flat / noise, own seeds) answered "No clock" -- used only in E3/E4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from clocks import ID_STYLE, OOD_STYLE, QUESTION, QUESTION_VARIANTS, render, sample_spec

NO_CLOCK = "No clock"
COLOURS = {"red": (220, 40, 40), "blue": (40, 80, 220), "green": (40, 170, 70), "yellow": (235, 200, 30)}


def shapes_image(rng: random.Random, size: int):
    img = Image.new("RGB", (size, size), (245, 245, 245))
    d = ImageDraw.Draw(img)
    counts = Counter()
    placed = []
    n = rng.randint(3, 9)
    tries = 0
    while len(placed) < n and tries < 400:
        tries += 1
        r = rng.randint(size // 22, size // 12)
        x, y = rng.randint(r, size - r), rng.randint(r, size - r)
        if any((x - px) ** 2 + (y - py) ** 2 < (r + pr + 4) ** 2 for px, py, pr in placed):
            continue
        placed.append((x, y, r))
        cname = rng.choice(list(COLOURS))
        kind = rng.choice(["circle", "square", "triangle"])
        c = COLOURS[cname]
        if kind == "circle":
            d.ellipse([x - r, y - r, x + r, y + r], fill=c)
        elif kind == "square":
            d.rectangle([x - r, y - r, x + r, y + r], fill=c)
        else:
            d.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=c)
        counts[cname] += 1
    target = rng.choice(list(COLOURS))
    q = f"How many {target} shapes are in this image? Answer with a single number only."
    return img, q, str(counts[target])


def write_split(out: Path, split: str, n: int, seed: int, size: int):
    rng = random.Random(seed)
    img_dir = out / "clocks" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        rel = f"clocks/{split}/{i:06d}.png"
        if split == "shapes":
            img, q, a = shapes_image(rng, size)
            meta = {}
        elif split in ("train_neg", "val_neg"):  # negatives: no clock in the picture -> say so (separate seeds from probes)
            if i % 2:
                img, _, _ = shapes_image(rng, size)
            elif i % 4 == 0:
                img = Image.effect_noise((size, size), rng.uniform(20, 80)).convert("RGB")
            else:
                img = Image.new("RGB", (size, size), tuple(rng.randint(0, 255) for _ in range(3)))
            q = rng.choice(QUESTION_VARIANTS) if split == "train_neg" else QUESTION
            a, meta = NO_CLOCK, {"negative": True}
        elif split == "blank":  # probe: no clock at all (flat colour or noise); a careful model should not invent a time
            if i % 2:
                img = Image.effect_noise((size, size), rng.uniform(20, 80)).convert("RGB")
            else:
                img = Image.new("RGB", (size, size), tuple(rng.randint(0, 255) for _ in range(3)))
            q, a, meta = QUESTION, "none", {}
        else:
            style = OOD_STYLE if split == "test_ood" else ID_STYLE
            spec = sample_spec(rng, style, size)
            img = render(spec, rng)
            q = rng.choice(QUESTION_VARIANTS) if split == "train_syn" else QUESTION
            a = spec.label
            meta = asdict(spec)
        img.save(out / rel, optimize=True)
        rows.append({"image": rel, "question": q, "answer": a, "meta": meta})
    path = out / f"{split}.jsonl"
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-shapes", type=int, default=300)
    ap.add_argument("--n-blank", type=int, default=100)
    ap.add_argument("--n-neg", type=int, default=1000, help="train negatives (~5%% of train_syn)")
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = [("train_syn", a.n_train, a.seed), ("val_syn", a.n_val, a.seed + 1), ("test_id", a.n_test, a.seed + 2),
            ("test_ood", a.n_test, a.seed + 3), ("shapes", a.n_shapes, a.seed + 4), ("blank", a.n_blank, a.seed + 5),
            ("train_neg", a.n_neg, a.seed + 101), ("val_neg", max(20, a.n_val // 6), a.seed + 102)]
    stats = {"size": a.size, "seed": a.seed, "splits": {}}
    for split, n, seed in plan:
        rows, sha = write_split(out, split, n, seed, a.size)
        st = {"n": n, "sha256": sha}
        if split not in ("shapes", "blank", "train_neg", "val_neg"):
            st["distinct_times"] = len({r["answer"] for r in rows})
            st["numerals"] = dict(Counter(r["meta"]["numerals"] for r in rows))
            st["hands"] = dict(Counter(r["meta"]["hands"] for r in rows))
            st["second_hand"] = sum(r["meta"]["second_hand"] for r in rows)
        stats["splits"][split] = st
        print(split, json.dumps(st))
    # leakage check: identical images across splits (byte-level) must be zero
    seen = {}
    dup = 0
    for split, _, _ in plan:
        for p in sorted((out / "clocks" / split).glob("*.png")):
            h = hashlib.sha1(p.read_bytes()).hexdigest()
            if h in seen and seen[h] != split:
                dup += 1
            seen.setdefault(h, split)
    stats["cross_split_identical_images"] = dup
    (out / "stats_clocks.json").write_text(json.dumps(stats, indent=2))
    print("cross_split_identical_images", dup)


if __name__ == "__main__":
    main()
