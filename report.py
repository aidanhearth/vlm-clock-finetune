"""Build the experiment log table, curves and a before/after picture from run folders (no matplotlib needed).

  python report.py --data data/clocks --base runs/E0-base --runs runs/E1,runs/E2 --best runs/E1 --out report
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14), (148, 103, 189), (140, 86, 75), (23, 190, 207)]


def font(px):
    return ImageFont.load_default(size=px)


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def hand_swap_rate(pred_path: Path) -> float | None:
    """Share of answers that read the hour from the minute hand and vice versa (+-5 min)."""
    import re
    rows = read_jsonl(pred_path)
    if not rows:
        return None

    def mins(t):
        m = re.search(r"(\d{1,2})\s*[:.h]\s*(\d{2})", t or "")
        return None if not m else (int(m.group(1)) % 12) * 60 + int(m.group(2))

    hit = 0
    for r in rows:
        p, g = mins(r.get("pred")), mins(r.get("answer"))
        if p is None or g is None:
            continue
        gh, gm = divmod(g, 60)
        swapped = ((gm // 5) % 12) * 60 + (gh * 5) % 60
        d = abs(p - swapped) % 720
        if min(d, 720 - d) <= 5 and not r.get("exact"):
            hit += 1
    return hit / len(rows)


def mcnemar_rows(base_dir: Path, run_dirs: list, splits=("test_real", "test_ext", "test_ood"), metric="exact"):
    """Paired exact McNemar test vs. the base model on the same test images (two-sided binomial on discordant pairs)."""
    import math
    out = ["| run vs base | split | only run right | only base right | p (exact McNemar) |", "|---|---|---|---|---|"]
    for rd in run_dirs:
        for sp in splits:
            A = {r["idx"]: r for r in read_jsonl(base_dir / f"pred_{sp}.jsonl")}
            B = {r["idx"]: r for r in read_jsonl(rd / "eval" / f"pred_{sp}.jsonl")}
            common = set(A) & set(B)
            if not common:
                continue
            b = sum(1 for i in common if B[i][metric] and not A[i][metric])
            c = sum(1 for i in common if A[i][metric] and not B[i][metric])
            n, k = b + c, min(b, c)
            pval = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
            out.append(f"| {rd.name} | {sp} | {b} | {c} | {pval:.4f} |")
    return out


def line_chart(series: dict, title: str, ylabel: str, path: Path, ymin=None, ymax=None, W=900, H=420):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    L, R, T, B = 70, 200, 40, 50
    xs = [x for pts in series.values() for x, _ in pts]
    ys = [y for pts in series.values() for _, y in pts]
    if not xs:
        return
    x0, x1 = min(xs), max(xs) or 1
    y0 = min(ys) if ymin is None else ymin
    y1 = max(ys) if ymax is None else ymax
    if y1 == y0:
        y1 = y0 + 1

    def P(x, y):
        return (L + (x - x0) / max(1e-9, x1 - x0) * (W - L - R), T + (1 - (y - y0) / (y1 - y0)) * (H - T - B))

    d.text((L, 10), title, fill="black", font=font(18))
    d.line([(L, T), (L, H - B), (W - R, H - B)], fill="black", width=1)
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        _, py = P(x0, yv)
        d.line([(L - 4, py), (W - R, py)], fill=(225, 225, 225))
        d.text((L - 8, py), f"{yv:.2f}", fill="black", font=font(12), anchor="rm")
    for i in range(5):
        xv = x0 + (x1 - x0) * i / 4
        px, _ = P(xv, y0)
        d.text((px, H - B + 8), f"{xv:.0f}", fill="black", font=font(12), anchor="mt")
    d.text(((L + W - R) / 2, H - 18), "optimizer step", fill="black", font=font(13), anchor="mm")
    d.text((8, T - 22), ylabel, fill="black", font=font(13))
    for k, (name, pts) in enumerate(series.items()):
        c = COLORS[k % len(COLORS)]
        pts = sorted(pts)
        if len(pts) > 1:
            d.line([P(x, y) for x, y in pts], fill=c, width=2)
        for x, y in pts if len(pts) < 30 else []:
            px, py = P(x, y)
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=c)
        d.rectangle([W - R + 15, T + 22 * k + 4, W - R + 27, T + 22 * k + 16], fill=c)
        d.text((W - R + 33, T + 22 * k), name, fill="black", font=font(13))
    img.save(path)


def before_after(data: Path, base_dir: Path, best_dir: Path, out: Path, n_per=6, seed=7):
    rng = random.Random(seed)
    tiles = []
    for split in ("test_id", "test_ood"):
        base = {r["idx"]: r for r in read_jsonl(base_dir / f"pred_{split}.jsonl")}
        tuned = {r["idx"]: r for r in read_jsonl(best_dir / f"pred_{split}.jsonl")}
        common = sorted(set(base) & set(tuned))
        if not common:
            continue
        # show an honest mix: mostly cases the base got wrong, plus at least one the tuned model still gets wrong
        fixed = [i for i in common if not base[i]["exact"] and tuned[i]["exact"]]
        still = [i for i in common if not tuned[i]["exact"]]
        rest = [i for i in common if i not in fixed and i not in still]
        pick = rng.sample(fixed, min(len(fixed), n_per - 1)) + rng.sample(still, min(len(still), 1))
        while len(pick) < n_per and rest:
            pick.append(rest.pop(rng.randrange(len(rest))))
        for i in pick:
            tiles.append((split, data / base[i]["path"], base[i]["answer"], base[i]["pred"], base[i]["exact"],
                          tuned[i]["pred"], tuned[i]["exact"]))
    if not tiles:
        return
    S, cap = 240, 78
    cols = 6
    rows = 2
    sheet = Image.new("RGB", (cols * S, rows * (S + cap) + 40), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 10), "Held-out test images: truth vs. base model vs. after LoRA fine-tune "
           "(top row: seen styles, bottom row: styles never seen in training)", fill="black", font=font(16))
    row_of = {"test_id": 0, "test_ood": 1}
    col_count = {"test_id": 0, "test_ood": 0}
    for split, p, gold, bp, bok, tp, tok in tiles:
        c = col_count[split]
        col_count[split] += 1
        x, y = c * S, 40 + row_of[split] * (S + cap)
        sheet.paste(Image.open(p).convert("RGB").resize((S, S)), (x, y))
        d.text((x + 6, y + S + 4), f"truth  {gold}", fill="black", font=font(15))
        d.text((x + 6, y + S + 24), f"base   {bp.replace(chr(10), ' ')[:16]}", fill=(0, 140, 0) if bok else (200, 0, 0), font=font(15))
        d.text((x + 6, y + S + 44), f"tuned  {tp.replace(chr(10), ' ')[:16]}", fill=(0, 140, 0) if tok else (200, 0, 0), font=font(15))
    sheet.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True, help="eval dir of the untouched base model")
    ap.add_argument("--runs", required=True, help="comma list of run dirs (each with metrics.jsonl, config.json, eval/)")
    ap.add_argument("--best", required=True, help="run dir whose eval/ is shown in the before/after picture")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)

    base = json.loads((Path(a.base) / "eval_summary.json").read_text())
    rows = [("E0 base (no training)", {}, {}, base)]
    loss_series, val_series = {}, {}
    for rd in [Path(r) for r in a.runs.split(",") if r]:
        cfg = json.loads((rd / "config.json").read_text())
        tsum = json.loads((rd / "train_summary.json").read_text()) if (rd / "train_summary.json").exists() else {}
        ev = json.loads((rd / "eval" / "eval_summary.json").read_text()) if (rd / "eval" / "eval_summary.json").exists() else {"splits": {}}
        rows.append((rd.name, cfg, tsum, ev))
        m = read_jsonl(rd / "metrics.jsonl")
        loss_series[rd.name] = [(r["step"], r["loss"]) for r in m if r.get("event") == "train"]
        val_series[rd.name] = [(r["step"], r["exact"]) for r in m if r.get("event") == "val"]

    def f(x):
        return "" if x is None else (f"{100 * x:.1f}%" if isinstance(x, float) and x <= 1 else str(x))

    def cell(d):
        if not d:
            return "-"
        return f"{f(d.get('exact'))} / {f(d.get('within5'))} / {f(d.get('hour_ok'))} / {d.get('mean_abs_err_min', '')}"

    # table 1: how each run was trained
    t1 = ["| run | train split | LoRA on | r / alpha / lr | steps | train time | peak GPU mem | best val exact |",
          "|---|---|---|---|---|---|---|---|"]
    # table 2: held-out results. exact / within 5 min / hour right / mean abs error (min)
    t2 = ["| run | our clocks, seen styles | our clocks, **unseen** styles | another team's clocks (never trained) |"
          " **real photos** (TickTockVQA test) | shapes counting (forgetting check) | blank image: still answers a time |",
          "|---|---|---|---|---|---|---|"]
    for name, cfg, tsum, ev in rows:
        sp = ev.get("splits", {})
        if cfg:
            t1.append(f"| {name} | {cfg.get('train_split', '-')} | {cfg.get('targets', '-')} | "
                      f"{cfg.get('lora_r')} / {cfg.get('lora_alpha') or 2 * cfg.get('lora_r', 0)} / {cfg.get('lr')} | "
                      f"{tsum.get('steps', '-')} | "
                      f"{round(tsum['train_sec'] / 60, 1) if 'train_sec' in tsum else '-'} min | "
                      f"{tsum.get('peak_mem_gb', '-')} GB | {f(tsum.get('best_val_exact'))} |")
        t2.append(f"| {name} | {cell(sp.get('test_id'))} | {cell(sp.get('test_ood'))} | {cell(sp.get('test_ext'))} | "
                  f"{cell(sp.get('test_real'))} | {f(sp.get('shapes', {}).get('exact'))} | "
                  f"{f(sp.get('blank', {}).get('says_a_time'))} |")
    t3 = ["| run | real photos: hand-swap errors (hour read from the minute hand or vice versa) |", "|---|---|"]
    for name, cfg, tsum, ev in rows:
        ev_dir = Path(a.base) if not cfg else Path(a.runs.split(",")[[Path(r).name for r in a.runs.split(",")].index(name)]) / "eval"
        hs = hand_swap_rate(ev_dir / "pred_test_real.jsonl")
        t3.append(f"| {name} | {f(round(hs, 4)) if hs is not None else '-'} |")
    t4 = mcnemar_rows(Path(a.base), [Path(r) for r in a.runs.split(",") if r])
    lines = (["Cells: exact / within 5 min / hour right / mean abs error in minutes.", ""] + t2 + ["", ""] + t1
             + ["", ""] + t3 + ["", "Paired significance vs. base (exact match, same images):", ""] + t4)
    (out / "results_table.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps([{"run": n, "config": c, "train": t, "eval": e} for n, c, t, e in rows],
                                                 indent=2))
    line_chart(loss_series, "Training loss (answer tokens only)", "loss", out / "loss_curves.png", ymin=0)
    line_chart(val_series, "Validation exact-match, used only to pick checkpoints (E1: synthetic val; E2-E4: synthetic + real + no-clock val)", "exact",
               out / "val_curves.png", ymin=0, ymax=1)
    before_after(data, Path(a.base), Path(a.best) / "eval", out / "before_after.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
