"""G3 cross-modal relations (D-026/D-027). Synthetic scenes of two objects in a controlled relation, rendered from
Twemoji 15.0 SVGs (@twemoji/svg 15.0.0 on npm; graphics CC-BY 4.0, Twitter Inc. and contributors), copied to
data/external/twemoji (git-ignored). Matching sentences for the language models.

Relations (X = first object, Y = second object; 'jar' is a drawn transparent container):
  spatial    above / below / left / right        X and Y apart (gap), positions jittered
  support    on / under                          X resting on Y / Y resting on X (contact, no gap)
  size       bigger / smaller                    side by side on one ground line, X scaled up / down
  contain    inside / beside                     X inside the jar / X next to the jar
'above' vs 'on' (and 'below' vs 'under') differ only by contact: a test of physical relation beyond layout.
Causal relations are not rendered: a still image cannot show causation defensibly (D-027).

Objects are split three ways (stratified natural / artifact, seeded): fit (maps and probes are trained on pairs of
fit objects), explore (pairs of unseen objects, used while developing), confirm (pairs of unseen objects, one look).
"""
from __future__ import annotations

import io
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.join(ROOT, "data", "external", "twemoji")

NATURAL = {"cat": "1f408", "dog": "1f415", "fish": "1f41f", "bird": "1f426", "duck": "1f986", "rabbit": "1f407",
           "turtle": "1f422", "snail": "1f40c", "frog": "1f438", "bee": "1f41d", "butterfly": "1f98b",
           "ladybug": "1f41e", "mouse": "1f401", "pig": "1f416", "chicken": "1f414", "elephant": "1f418",
           "apple": "1f34e", "banana": "1f34c", "lemon": "1f34b", "carrot": "1f955", "mushroom": "1f344",
           "sunflower": "1f33b", "tree": "1f333", "cactus": "1f335", "grapes": "1f347", "strawberry": "1f353",
           "egg": "1f95a", "pear": "1f350", "tomato": "1f345", "leaf": "1f343"}
ARTIFACT = {"car": "1f697", "bicycle": "1f6b2", "clock": "23f0", "key": "1f511", "book": "1f4d5", "pencil": "270f",
            "cup": "2615", "gift": "1f381", "teddy bear": "1f9f8", "balloon": "1f388", "ball": "26bd",
            "hammer": "1f528", "chair": "1fa91", "light bulb": "1f4a1", "phone": "1f4f1", "shoe": "1f45f",
            "guitar": "1f3b8", "watch": "231a", "sock": "1f9e6", "candle": "1f56f", "scissors": "2702",
            "umbrella": "2602", "lamp": "1fa94", "bell": "1f514", "drum": "1f941", "camera": "1f4f7", "hat": "1f3a9",
            "backpack": "1f392", "bread": "1f35e", "cheese": "1f9c0"}
PAIR_RELS = ["above", "below", "left", "right", "on", "under", "bigger", "smaller"]
JAR_RELS = ["inside", "beside"]
PHRASE = {"above": "above", "below": "below", "left": "to the left of", "right": "to the right of",
          "on": "on top of", "under": "under", "bigger": "bigger than", "smaller": "smaller than",
          "inside": "inside", "beside": "next to"}
TEMPLATES = ["The {x} is {r} the {y}", "In the picture, the {x} is {r} the {y}"]
KIND = {"above": "spatial", "below": "spatial", "left": "spatial", "right": "spatial", "on": "support",
        "under": "support", "bigger": "size", "smaller": "size", "inside": "contain", "beside": "contain"}


def objects():
    return [dict(name=n, code=c, natural=True) for n, c in NATURAL.items()] + \
           [dict(name=n, code=c, natural=False) for n, c in ARTIFACT.items()]


def object_split(seed=0):
    """name -> 'fit' (20+20... see counts) / 'explore' / 'confirm'; stratified: natural and artifact each 18/6/6."""
    rng = np.random.default_rng(seed)
    out = {}
    for group in (NATURAL, ARTIFACT):
        names = sorted(group)
        p = rng.permutation(len(names))
        for k, i in enumerate(p):
            out[names[i]] = "fit" if k < 18 else ("explore" if k < 24 else "confirm")
    return out


def stimuli(seed=0, n_fit_pairs=160, n_test_pairs=40, n_jitter=2):
    """List of scene dicts: pair (x, y) or (x, 'jar'), relation, split, jitter, sentence templates."""
    rng = np.random.default_rng(seed + 1)
    sp = object_split(seed)
    out = []
    for split, n in (("fit", n_fit_pairs), ("explore", n_test_pairs), ("confirm", n_test_pairs)):
        names = sorted(k for k, v in sp.items() if v == split)
        allp = [(a, b) for a in names for b in names if a != b]
        pick = [allp[i] for i in rng.permutation(len(allp))[:n]]
        for pi, (x, y) in enumerate(pick):
            for r in PAIR_RELS:
                for j in range(n_jitter):
                    out.append(dict(split=split, pair=f"{x}|{y}", x=x, y=y, rel=r, jitter=j))
        for x in names:
            for r in JAR_RELS:
                for j in range(n_jitter):
                    out.append(dict(split=split, pair=f"{x}|jar", x=x, y="jar", rel=r, jitter=j))
    for k, s in enumerate(out):
        s["id"] = k
        s["sentences"] = [t.format(x=s["x"], r=PHRASE[s["rel"]], y=s["y"]) for t in TEMPLATES]
    return out


ICONS = os.path.join(ROOT, "data", "stimuli", "relations_icons")  # 256-px PNGs rasterised once from the SVGs


def _icon(name, size):
    from PIL import Image
    code = {**NATURAL, **ARTIFACT}[name]
    im = Image.open(os.path.join(ICONS, f"{code}.png")).convert("RGBA").resize((size, size), Image.LANCZOS)
    bb = im.getbbox()  # crop the transparent margin so contact means contact
    return im.crop(bb) if bb else im


def render(s, seed=0, W=224):
    """Render one scene (deterministic in (s['id'], seed))."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed * 100003 + s["id"])
    bg = Image.new("RGBA", (W, W), (255, 255, 255, 255))
    jx, jy = (int(v) for v in rng.integers(-10, 11, 2))
    r = s["rel"]

    def paste(im, cx, bottom):  # place by horizontal centre and bottom edge
        bg.paste(im, (int(cx - im.width / 2), int(bottom - im.height)), im)
    if r in ("inside", "beside"):
        X = _icon(s["x"], 56)
        jw, jh = 92, 104
        side = 1 if rng.random() < 0.5 else -1
        jcx = W / 2 + jx + (0 if r == "inside" else side * 48)
        jb = 196 + jy // 2
        if r == "inside":
            paste(X, jcx, jb - 6)
        else:
            paste(X, jcx - side * (jw / 2 + 12 + X.width / 2), jb)
        d = ImageDraw.Draw(bg)
        x0, x1, y0 = jcx - jw / 2, jcx + jw / 2, jb - jh
        d.line([(x0, y0), (x0, jb), (x1, jb), (x1, y0)], fill=(110, 140, 170, 255), width=4)  # open-top jar
        d.line([(x0 - 6, y0), (x0 + 6, y0)], fill=(110, 140, 170, 255), width=4)
        d.line([(x1 - 6, y0), (x1 + 6, y0)], fill=(110, 140, 170, 255), width=4)
        return bg.convert("RGB")
    if r in ("bigger", "smaller"):
        big, small = (s["x"], s["y"]) if r == "bigger" else (s["y"], s["x"])
        B, S = _icon(big, 104), _icon(small, 44)
        side = 1 if rng.random() < 0.5 else -1
        ground = 190 + jy // 2
        paste(B, W / 2 + jx - side * 46, ground); paste(S, W / 2 + jx + side * 56, ground)
        return bg.convert("RGB")
    X, Y = _icon(s["x"], 64), _icon(s["y"], 64)
    cx = W / 2 + jx
    if r in ("above", "below"):
        top, bot = (X, Y) if r == "above" else (Y, X)
        ox = int(rng.integers(-14, 15))
        paste(bot, cx, 200 + jy // 2); paste(top, cx + ox, 200 + jy // 2 - bot.height - 34)
    elif r in ("on", "under"):
        top, bot = (X, Y) if r == "on" else (Y, X)
        paste(bot, cx, 200 + jy // 2); paste(top, cx, 200 + jy // 2 - bot.height + 2)  # 2 px overlap = contact
    else:  # left / right
        a, b = (X, Y) if r == "left" else (Y, X)
        cy = 150 + jy
        paste(a, cx - 52, cy); paste(b, cx + 52, cy)
    return bg.convert("RGB")


# ---------------------------------------------------------------------------------------------------------------
# G3b (FINDINGS 2026-12-13 G3 diagnosis): scenes where the LAYOUT TYPE is not pixel-linear. Same objects, pairs,
# relations and sentences as v1 (stimuli()), but each render draws a random global scale, a random absolute
# position for the pair, a random relation geometry within a range, a smooth random-colour background, and one
# distractor icon (another object of the same split, not in the pair) placed away from the pair.
# ---------------------------------------------------------------------------------------------------------------
def _background(rng, W):
    from PIL import Image
    g = rng.normal(size=(4, 4, 3))                      # low-frequency colour field, upsampled
    im = Image.fromarray(((g - g.min()) / (np.ptp(g) + 1e-9) * 90 + 140).astype(np.uint8), "RGB")
    return im.resize((W, W), Image.BICUBIC).convert("RGBA")


def render_v2(s, seed=0, W=224, distractors=None, return_boxes=False):
    """Render one G3b scene, deterministic in (s['id'], seed). distractors: names usable as the distractor.
    return_boxes (added 2026-12-14 for VR-1; image unchanged): also return the pasted boxes in paste order
    (vertical relations: [bottom object, top object])."""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed * 100019 + s["id"] + 7)
    bg = _background(rng, W)
    sc = float(rng.uniform(0.55, 1.0))                  # global scale
    r = s["rel"]
    boxes = []

    def paste(im, x0, y0):
        bg.paste(im, (int(x0), int(y0)), im); boxes.append((x0, y0, x0 + im.width, y0 + im.height))
    if r in ("inside", "beside"):
        X = _icon(s["x"], max(16, int(56 * sc)))
        jw, jh = int(92 * sc), int(104 * sc)
        gapb = int(rng.uniform(8, 20) * sc)
        totw = jw + (0 if r == "inside" else X.width + gapb)
        ox = float(rng.uniform(4, W - totw - 4)); jb = float(rng.uniform(jh + 4, W - 4))
        side = 1 if rng.random() < 0.5 else -1
        jx0 = ox if (r == "inside" or side < 0) else ox + X.width + gapb
        if r == "inside":
            paste(X, jx0 + (jw - X.width) / 2 + rng.uniform(-0.1, 0.1) * jw, jb - 6 * sc - X.height)
        else:
            xx = jx0 + jw + gapb if side < 0 else ox
            paste(X, xx, jb - X.height)
        d = ImageDraw.Draw(bg); col = tuple(int(c) for c in rng.integers(40, 120, 3)) + (255,)
        lw = max(2, int(4 * sc))
        d.line([(jx0, jb - jh), (jx0, jb), (jx0 + jw, jb), (jx0 + jw, jb - jh)], fill=col, width=lw)
        boxes.append((jx0, jb - jh, jx0 + jw, jb))
    elif r in ("bigger", "smaller"):
        big, small = (s["x"], s["y"]) if r == "bigger" else (s["y"], s["x"])
        B = _icon(big, max(24, int(104 * sc))); Sm = _icon(small, max(12, int(104 * sc / rng.uniform(2.0, 2.6))))
        gap = rng.uniform(6, 30) * sc
        tw = B.width + gap + Sm.width
        ox = float(rng.uniform(4, W - tw - 4)); gy = float(rng.uniform(B.height + 4, W - 4))
        first, second = (B, Sm) if rng.random() < 0.5 else (Sm, B)
        paste(first, ox, gy - first.height); paste(second, ox + first.width + gap, gy - second.height)
    else:
        X, Y = _icon(s["x"], max(16, int(64 * sc))), _icon(s["y"], max(16, int(64 * sc)))
        if r in ("above", "below", "on", "under"):
            top, bot = (X, Y) if r in ("above", "on") else (Y, X)
            gap = rng.uniform(18, 50) * sc if r in ("above", "below") else -2
            th = top.height + gap + bot.height
            ox = float(rng.uniform(4 + 16, W - max(top.width, bot.width) - 4 - 16)); oy = float(rng.uniform(4, W - th - 4))
            dx = rng.uniform(-14, 14) * sc if r in ("above", "below") else (bot.width - top.width) / 2 * 0 + rng.uniform(-4, 4) * sc
            paste(bot, ox, oy + top.height + gap)
            paste(top, ox + (bot.width - top.width) / 2 + dx, oy)
        else:
            a, b = (X, Y) if r == "left" else (Y, X)
            gap = rng.uniform(18, 50) * sc
            tw = a.width + gap + b.width
            ox = float(rng.uniform(4, W - tw - 4)); oy = float(rng.uniform(4 + 10, W - max(a.height, b.height) - 4 - 10))
            dy = rng.uniform(-10, 10) * sc
            paste(a, ox, oy); paste(b, ox + a.width + gap, oy + dy)
    if distractors:
        names = [n for n in distractors if n not in (s["x"], s["y"])]
        D = _icon(names[int(rng.integers(len(names)))], max(16, int(56 * float(rng.uniform(0.55, 1.0)))))
        x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes); x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
        for _ in range(200):                             # place away from the pair (>= 10 px), else skip
            px, py = float(rng.uniform(0, W - D.width)), float(rng.uniform(0, W - D.height))
            if px + D.width + 10 < x0 or px > x1 + 10 or py + D.height + 10 < y0 or py > y1 + 10:
                bg.paste(D, (int(px), int(py)), D); break
    return (bg.convert("RGB"), boxes[:2]) if return_boxes else bg.convert("RGB")
