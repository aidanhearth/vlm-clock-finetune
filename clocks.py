"""Synthetic analog-clock images with exact labels, plus answer parsing and scoring.

Why clocks: off-the-shelf vision-language models are known to misread analog
clocks, the label is exact (no human annotation noise), and we can hold out
whole visual styles to test generalisation instead of memorisation.

Style split
-----------
train / val / test_id : numerals in {arabic, none, quarters}, hands in {line, tapered},
                        palettes 0-5
test_ood              : roman numerals, arrow / skeleton hands, palettes 6-8,
                        stronger tilt and squash -- never seen in training.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, asdict

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROMAN = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]

# (background, face, rim, ticks/numerals, hour hand, minute hand)
PALETTES = [
    ((235, 235, 230), (255, 255, 255), (30, 30, 30), (20, 20, 20), (10, 10, 10), (10, 10, 10)),
    ((60, 90, 140), (250, 248, 240), (200, 170, 90), (40, 40, 40), (30, 30, 30), (30, 30, 30)),
    ((200, 220, 200), (245, 245, 245), (90, 90, 90), (60, 60, 60), (20, 40, 90), (20, 40, 90)),
    ((240, 220, 200), (255, 250, 235), (120, 70, 30), (90, 50, 20), (60, 30, 10), (60, 30, 10)),
    ((30, 30, 35), (230, 230, 230), (180, 180, 180), (20, 20, 20), (20, 20, 20), (200, 30, 30)),
    ((180, 200, 230), (255, 255, 255), (0, 90, 160), (0, 60, 120), (0, 0, 0), (0, 0, 0)),
    # held-out palettes (OOD only)
    ((20, 20, 20), (25, 25, 30), (200, 200, 200), (235, 235, 235), (240, 240, 240), (240, 200, 60)),
    ((250, 200, 210), (255, 235, 240), (190, 60, 100), (150, 40, 80), (90, 20, 50), (90, 20, 50)),
    ((210, 230, 210), (40, 70, 50), (220, 200, 140), (240, 230, 200), (250, 240, 210), (250, 240, 210)),
]

ID_STYLE = dict(numerals=["arabic", "none", "quarters"], hands=["line", "tapered"], palettes=list(range(0, 6)),
                tilt=8.0, squash=0.10)
OOD_STYLE = dict(numerals=["roman"], hands=["arrow", "skeleton"], palettes=[6, 7, 8], tilt=14.0, squash=0.18)

QUESTION = "What time does this clock show? Answer with the time only, in 12-hour HH:MM format."
QUESTION_VARIANTS = [
    QUESTION,
    "Read the analog clock. Reply only with the time as HH:MM (12-hour).",
    "What time is it on this clock face? Give just HH:MM, 12-hour clock.",
    "Tell me the time shown by the hands of this clock, formatted HH:MM (12-hour).",
]


@dataclass
class ClockSpec:
    hour: int  # 1..12
    minute: int  # 0..59
    numerals: str
    hands: str
    palette: int
    second_hand: bool
    tilt_deg: float
    squash: float
    size: int

    @property
    def label(self) -> str:
        return f"{self.hour:02d}:{self.minute:02d}"


def _font(px: int):
    try:
        return ImageFont.load_default(size=px)  # Pillow >= 10.1 ships a scalable font
    except TypeError:  # pragma: no cover
        return ImageFont.load_default()


def _hand_polygon(cx, cy, ang, length, width, style, tail=0.15):
    """Return list of polygons/lines for a hand pointing at angle ang (radians, 0 = 12 o'clock, clockwise)."""
    dx, dy = math.sin(ang), -math.cos(ang)
    px, py = -dy, dx  # perpendicular
    tip = (cx + dx * length, cy + dy * length)
    back = (cx - dx * length * tail, cy - dy * length * tail)
    if style == "line":
        return [("line", [back, tip], width)]
    if style == "tapered":
        w = width
        return [("poly", [(back[0] + px * w, back[1] + py * w), (tip[0] + px * w * 0.15, tip[1] + py * w * 0.15),
                          (tip[0] - px * w * 0.15, tip[1] - py * w * 0.15), (back[0] - px * w, back[1] - py * w)])]
    if style == "arrow":
        shaft_end = (cx + dx * length * 0.78, cy + dy * length * 0.78)
        w = width * 1.8
        head = [(tip[0], tip[1]), (shaft_end[0] + px * w, shaft_end[1] + py * w),
                (shaft_end[0] - px * w, shaft_end[1] - py * w)]
        return [("line", [back, shaft_end], max(2, int(width * 0.6))), ("poly", head)]
    if style == "skeleton":  # hollow diamond hand
        mid = (cx + dx * length * 0.35, cy + dy * length * 0.35)
        w = width * 1.6
        pts = [back, (mid[0] + px * w, mid[1] + py * w), tip, (mid[0] - px * w, mid[1] - py * w)]
        return [("outline", pts, max(2, int(width * 0.45)))]
    raise ValueError(style)


def render(spec: ClockSpec, rng: random.Random) -> Image.Image:
    S = spec.size
    big = S * 2  # supersample for clean edges
    bg, face, rim, ink, hcol, mcol = PALETTES[spec.palette]
    img = Image.new("RGB", (big, big), bg)
    d = ImageDraw.Draw(img)

    # light background clutter so the clock is not always on a flat colour
    for _ in range(rng.randint(0, 6)):
        x0, y0 = rng.randint(0, big), rng.randint(0, big)
        r = rng.randint(big // 20, big // 5)
        c = tuple(max(0, min(255, v + rng.randint(-25, 25))) for v in bg)
        if rng.random() < 0.5:
            d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=c)
        else:
            d.rectangle([x0 - r, y0 - r // 2, x0 + r, y0 + r // 2], fill=c)

    R = big * rng.uniform(0.34, 0.44)
    cx = big / 2 + rng.uniform(-0.05, 0.05) * big
    cy = big / 2 + rng.uniform(-0.05, 0.05) * big
    rim_w = max(4, int(R * rng.uniform(0.03, 0.08)))
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=face, outline=rim, width=rim_w)

    # ticks
    tick_style = rng.choice(["minute+hour", "hour", "dots"])
    for i in range(60):
        a = math.radians(i * 6)
        is_hour = i % 5 == 0
        if tick_style == "hour" and not is_hour:
            continue
        r_out = R - rim_w * 1.2
        if tick_style == "dots":
            rr = R * (0.025 if is_hour else 0.010)
            x, y = cx + math.sin(a) * (r_out - rr * 2), cy - math.cos(a) * (r_out - rr * 2)
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=ink)
            continue
        r_in = r_out - (R * 0.09 if is_hour else R * 0.04)
        w = max(2, int(R * (0.022 if is_hour else 0.008)))
        d.line([(cx + math.sin(a) * r_in, cy - math.cos(a) * r_in), (cx + math.sin(a) * r_out, cy - math.cos(a) * r_out)],
               fill=ink, width=w)

    # numerals
    if spec.numerals != "none":
        font = _font(int(R * rng.uniform(0.14, 0.19)))
        r_num = R * 0.72
        for i in range(12):
            if spec.numerals == "quarters" and i % 3 != 0:
                continue
            txt = ROMAN[i] if spec.numerals == "roman" else str(12 if i == 0 else i)
            a = math.radians(i * 30)
            x, y = cx + math.sin(a) * r_num, cy - math.cos(a) * r_num
            d.text((x, y), txt, fill=ink, font=font, anchor="mm")

    # hands (hour hand moves continuously with minutes)
    h_ang = math.radians(((spec.hour % 12) + spec.minute / 60.0) * 30.0)
    m_ang = math.radians(spec.minute * 6.0)
    hw = R * rng.uniform(0.035, 0.06)
    mw = hw * rng.uniform(0.55, 0.8)
    parts = [(hcol, _hand_polygon(cx, cy, h_ang, R * rng.uniform(0.45, 0.55), hw, spec.hands)),
             (mcol, _hand_polygon(cx, cy, m_ang, R * rng.uniform(0.75, 0.88), mw, spec.hands))]
    if spec.second_hand:  # distractor: thin, long, red-ish, random angle
        s_ang = math.radians(rng.uniform(0, 360))
        parts.append(((200, 30, 30) if spec.palette != 4 else (240, 200, 0),
                      [("line", [(cx - math.sin(s_ang) * R * 0.2, cy + math.cos(s_ang) * R * 0.2),
                                 (cx + math.sin(s_ang) * R * 0.9, cy - math.cos(s_ang) * R * 0.9)], max(2, int(R * 0.008)))]))
    for col, shapes in parts:
        for shp in shapes:
            if shp[0] == "line":
                d.line(shp[1], fill=col, width=int(shp[2]))
            elif shp[0] == "poly":
                d.polygon(shp[1], fill=col)
            elif shp[0] == "outline":
                d.line(shp[1] + [shp[1][0]], fill=col, width=int(shp[2]), joint="curve")
    cap = R * 0.04
    d.ellipse([cx - cap, cy - cap, cx + cap, cy + cap], fill=hcol)

    # geometric nuisance: tilt + squash (a clock seen slightly off-axis)
    if spec.squash:
        img = img.resize((big, max(8, int(big * (1 - spec.squash)))), Image.BICUBIC)
        canvas = Image.new("RGB", (big, big), bg)
        canvas.paste(img, (0, (big - img.size[1]) // 2))
        img = canvas
    if spec.tilt_deg:
        img = img.rotate(spec.tilt_deg, resample=Image.BICUBIC, fillcolor=bg)
    img = img.resize((S, S), Image.LANCZOS)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return img


def sample_spec(rng: random.Random, style: dict, size: int, hour: int | None = None, minute: int | None = None) -> ClockSpec:
    t = rng.randrange(720) if hour is None else ((hour % 12) * 60 + minute)
    h, m = divmod(t, 60)
    return ClockSpec(hour=12 if h == 0 else h, minute=m,
                     numerals=rng.choice(style["numerals"]), hands=rng.choice(style["hands"]),
                     palette=rng.choice(style["palettes"]), second_hand=rng.random() < 0.3,
                     tilt_deg=rng.uniform(-style["tilt"], style["tilt"]),
                     squash=rng.uniform(0, style["squash"]), size=size)


# ---------------------------------------------------------------- scoring
_TIME_RE = re.compile(r"(\d{1,2})\s*[:.h]\s*(\d{2})")


def parse_time(text: str):
    """Return minutes-past-12 in [0, 720) or None."""
    m = _TIME_RE.search(text or "")
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 24:
        return None
    return (h % 12) * 60 + mi


def score(pred_text: str, label: str) -> dict:
    gold = parse_time(label)
    pred = parse_time(pred_text)
    if gold is None:  # negative sample: the right answer is "No clock"
        ok = pred is None and "no clock" in (pred_text or "").lower()
        return dict(parsed=True, exact=ok, hour_ok=ok, within1=ok, within5=ok, abs_err_min=0 if ok else 360)
    if pred is None:
        return dict(parsed=False, exact=False, hour_ok=False, within1=False, within5=False, abs_err_min=360)
    err = abs(pred - gold) % 720
    err = min(err, 720 - err)
    return dict(parsed=True, exact=err == 0, hour_ok=(pred // 60) == (gold // 60), within1=err <= 1,
                within5=err <= 5, abs_err_min=err)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    keys = ["parsed", "exact", "hour_ok", "within1", "within5"]
    out = {"n": n}
    for k in keys:
        out[k] = round(sum(1 for r in rows if r[k]) / n, 4)
    errs = sorted(r["abs_err_min"] for r in rows)
    out["mean_abs_err_min"] = round(sum(errs) / n, 2)
    out["median_abs_err_min"] = errs[n // 2]
    return out


if __name__ == "__main__":  # quick self-test
    assert parse_time("It is 04:37.") == 4 * 60 + 37
    assert parse_time("12:05") == 5
    assert score("3:59", "04:00")["within1"] and not score("3:59", "04:00")["exact"]
    assert score("11:58", "12:01")["abs_err_min"] == 3
    rng = random.Random(0)
    for st in (ID_STYLE, OOD_STYLE):
        for _ in range(3):
            render(sample_spec(rng, st, 448), rng)
    print("ok", asdict(sample_spec(random.Random(1), ID_STYLE, 448)))
