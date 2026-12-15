"""G3c (docs/h033_redesign.md): 16 two-object relations, several per layout signature, rendered from the same Twemoji
icons as G3/G3b (lab/data/relations.py), with an exactly matched box-only rendering and per-scene layout descriptors.

Relations (X = first object, Y = second object):
  above, below, far above             vertical, gap (far above: large gap)
  on, under                           vertical, contact
  left of, right of                   horizontal, gap, ordered
  near, far from                      horizontal, small / large gap, side random
  against                             horizontal, contact, side random
  leaning on                          X tilted 18-30 deg toward Y, touching Y's side, side random
  in front of, behind                 overlapping, X drawn over Y / under Y
  bigger than, smaller than, same size as   side by side on one ground line
Matched contrasts: above/on, below/under (contact only); near/against (contact only); in front of/behind (z-order
only); left of/right of (mirror); above/far above and near/far from (gap size).

Design deviation from the redesign doc (declared in FINDINGS): every object pair appears under every relation, as in
G3/G3b, because the leave-two-out 2v2 needs within-pair centring to remove object identity exactly. Object identity
therefore cannot create cross-relation similarity (it is subtracted per pair).

box_only=True draws, at exactly the same positions, sizes, rotations and paste order, a filled rectangle (random colour,
dark 2-px outline) for each icon, including the distractor. Geometry uses the same random stream in both modes.
"""
from __future__ import annotations

import numpy as np

from lab.data.relations import _background, _icon, object_split

RELS = ["above", "below", "far above", "on", "under", "left of", "right of", "near", "far from", "against",
        "leaning on", "in front of", "behind", "bigger than", "smaller than", "same size as"]
PHRASE = {"above": "above", "below": "below", "far above": "far above", "on": "on top of", "under": "under",
          "left of": "to the left of", "right of": "to the right of", "near": "near", "far from": "far from",
          "against": "pressed against", "leaning on": "leaning on", "in front of": "in front of", "behind": "behind",
          "bigger than": "bigger than", "smaller than": "smaller than", "same size as": "the same size as"}
TEMPLATES = ["The {x} is {r} the {y}", "In the picture, the {x} is {r} the {y}"]
DESC = ["dx", "dy", "adx", "ady", "hgap", "vgap", "overlap", "z", "logarea", "rot", "size"]


def stimuli(seed=0, n_fit_pairs=120, n_test_pairs=40, n_jitter=2):
    rng = np.random.default_rng(seed + 11)
    sp = object_split(seed)
    out = []
    for split, n in (("fit", n_fit_pairs), ("explore", n_test_pairs), ("confirm", n_test_pairs)):
        names = sorted(k for k, v in sp.items() if v == split)
        allp = [(a, b) for a in names for b in names if a != b]
        for x, y in [allp[i] for i in rng.permutation(len(allp))[:n]]:
            for r in RELS:
                for j in range(n_jitter):
                    out.append(dict(split=split, pair=f"{x}|{y}", x=x, y=y, rel=r, jitter=j))
    for k, s in enumerate(out):
        s["id"] = k
        s["sentences"] = [t.format(x=s["x"], r=PHRASE[s["rel"]], y=s["y"]) for t in TEMPLATES]
    return out


def _box_image(w, h, col):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (w, h), col)
    ImageDraw.Draw(im).rectangle([0, 0, w - 1, h - 1], outline=(30, 30, 30, 255), width=2)
    return im


def render(s, seed=0, W=224, distractors=None, box_only=False):
    """Returns (RGB image, descriptor dict). Deterministic in (s['id'], seed); identical geometry for box_only."""
    rng = np.random.default_rng(seed * 100043 + s["id"] + 3)
    crng = np.random.default_rng(seed * 7919 + s["id"] + 5)  # colours for box mode only: separate stream
    bg = _background(rng, W)
    sc = float(rng.uniform(0.55, 1.0))
    r = s["rel"]
    placed = {}  # role -> (x0, y0, x1, y1, order, rot)
    order = [0]

    def icon(name, size, rot=0.0):
        im = _icon(name, max(12, int(size)))
        if box_only:
            col = tuple(int(c) for c in crng.integers(30, 230, 3)) + (255,)
            im = _box_image(im.width, im.height, col)
        if rot:  # not cropped afterwards: the canvas is the rotated rectangle's bbox in both modes
            im = im.rotate(rot, expand=True, resample=3)
        return im

    def paste(role, im, x0, y0, rot=0.0):
        bg.paste(im, (int(x0), int(y0)), im)
        placed[role] = (x0, y0, x0 + im.width, y0 + im.height, order[0], rot); order[0] += 1

    base = 64 * sc
    if r in ("above", "below", "far above", "on", "under"):
        s2 = min(sc, 0.72) if r == "far above" else sc
        X, Y = icon(s["x"], 64 * s2), icon(s["y"], 64 * s2)
        xtop = r in ("above", "far above", "on")
        top, bot, rt, rb = (X, Y, "x", "y") if xtop else (Y, X, "y", "x")
        gap = {"above": rng.uniform(18, 50), "below": rng.uniform(18, 50), "far above": rng.uniform(80, 110)}.get(r, -2.0)
        gap = gap * s2 if gap > 0 else gap
        th = top.height + gap + bot.height
        ox = float(rng.uniform(20, max(21, W - max(top.width, bot.width) - 20))); oy = float(rng.uniform(4, max(5, W - th - 4)))
        dx = rng.uniform(-14, 14) * s2 if gap > 0 else rng.uniform(-4, 4) * s2
        paste(rb, bot, ox, oy + top.height + gap)
        paste(rt, top, ox + (bot.width - top.width) / 2 + dx, oy)
    elif r in ("left of", "right of", "near", "far from", "against"):
        s2 = min(sc, 0.6) if r == "far from" else sc
        X, Y = icon(s["x"], 64 * s2), icon(s["y"], 64 * s2)
        if r == "left of":
            xleft = True
        elif r == "right of":
            xleft = False
        else:
            xleft = bool(rng.random() < 0.5)
        a, b, ra, rb = (X, Y, "x", "y") if xleft else (Y, X, "y", "x")
        gap = {"left of": rng.uniform(18, 50) * s2, "right of": rng.uniform(18, 50) * s2, "near": rng.uniform(10, 22) * s2,
               "far from": rng.uniform(95, 125) * s2, "against": -2.0}[r]
        tw = a.width + gap + b.width
        ox = float(rng.uniform(4, max(5, W - tw - 4))); oy = float(rng.uniform(14, max(15, W - max(a.height, b.height) - 14)))
        dy = rng.uniform(-10, 10) * s2
        if r == "against":  # share a ground line so they touch side to side
            dy = (a.height - b.height) + rng.uniform(-3, 3) * s2
        paste(ra, a, ox, oy); paste(rb, b, ox + a.width + gap, oy + dy)
    elif r == "leaning on":
        Y = icon(s["y"], base)
        ang = float(rng.uniform(18, 30))
        xleft = bool(rng.random() < 0.5)
        X = icon(s["x"], base * 0.9, rot=-ang if xleft else ang)  # PIL rotates counter-clockwise; lean toward Y
        tw = X.width + Y.width - 10
        ox = float(rng.uniform(4, max(5, W - tw - 4))); gy = float(rng.uniform(max(X.height, Y.height) + 4, W - 4))
        if xleft:
            paste("y", Y, ox + X.width - 10, gy - Y.height); paste("x", X, ox, gy - X.height, rot=ang)
        else:
            paste("y", Y, ox, gy - Y.height); paste("x", X, ox + Y.width - 10, gy - X.height, rot=ang)
    elif r in ("in front of", "behind"):
        X, Y = icon(s["x"], base), icon(s["y"], base)
        off = float(rng.uniform(0.35, 0.55)) * base
        xleft = bool(rng.random() < 0.5)
        tw = max(X.width, Y.width) + off
        ox = float(rng.uniform(4, max(5, W - tw - 4))); oy = float(rng.uniform(14, max(15, W - max(X.height, Y.height) - 14)))
        dyo = rng.uniform(-8, 8) * sc
        px, py = (ox, ox + off) if xleft else (ox + off, ox)
        if r == "in front of":  # Y first, X drawn over it
            paste("y", Y, py, oy + dyo); paste("x", X, px, oy)
        else:
            paste("x", X, px, oy); paste("y", Y, py, oy + dyo)
    else:  # bigger than / smaller than / same size as
        ratio = float(rng.uniform(2.0, 2.6))
        if r == "same size as":
            X, Y = icon(s["x"], 72 * sc), icon(s["y"], 72 * sc)
        else:
            big, small = ("x", "y") if r == "bigger than" else ("y", "x")
            sz = {big: 104 * sc, small: 104 * sc / ratio}
            X, Y = icon(s["x"], sz["x"]), icon(s["y"], sz["y"])
        gap = rng.uniform(6, 30) * sc
        tw = X.width + gap + Y.width
        ox = float(rng.uniform(4, max(5, W - tw - 4))); gy = float(rng.uniform(max(X.height, Y.height) + 4, W - 4))
        if rng.random() < 0.5:
            paste("x", X, ox, gy - X.height); paste("y", Y, ox + X.width + gap, gy - Y.height)
        else:
            paste("y", Y, ox, gy - Y.height); paste("x", X, ox + Y.width + gap, gy - X.height)
    if distractors:
        names = [n for n in distractors if n not in (s["x"], s["y"])]
        D = icon(names[int(rng.integers(len(names)))], 56 * float(rng.uniform(0.55, 1.0)))
        bx = [placed["x"], placed["y"]]
        x0 = min(b[0] for b in bx); y0 = min(b[1] for b in bx); x1 = max(b[2] for b in bx); y1 = max(b[3] for b in bx)
        for _ in range(200):
            px, py = float(rng.uniform(0, W - D.width)), float(rng.uniform(0, W - D.height))
            if px + D.width + 10 < x0 or px > x1 + 10 or py + D.height + 10 < y0 or py > y1 + 10:
                bg.paste(D, (int(px), int(py)), D); break
    return bg.convert("RGB"), descriptors(placed, W)


def descriptors(placed, W=224):
    x0, y0, x1, y1, ox, rx = placed["x"]; a0, b0, a1, b1, oy, _ = placed["y"]
    cx, cy, ax, ay = (x0 + x1) / 2, (y0 + y1) / 2, (a0 + a1) / 2, (b0 + b1) / 2
    hgap = max(a0 - x1, x0 - a1); vgap = max(b0 - y1, y0 - b1)
    iw, ih = max(0, min(x1, a1) - max(x0, a0)), max(0, min(y1, b1) - max(y0, b0))
    ax_, ay_ = (x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0)
    ov = iw * ih / max(1e-9, min(ax_, ay_))
    z = (1.0 if ox > oy else -1.0) if ov > 0.05 else 0.0
    return dict(dx=(cx - ax) / W, dy=(cy - ay) / W, adx=abs(cx - ax) / W, ady=abs(cy - ay) / W, hgap=hgap / W,
                vgap=vgap / W, overlap=ov, z=z, logarea=float(np.log(ax_ / max(1e-9, ay_))), rot=abs(rx) / 30,
                size=float(np.sqrt((ax_ + ay_) / 2)) / W)
