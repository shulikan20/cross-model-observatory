"""Sanity checks for VR-1a (render_v2 return_boxes, rows_meta roles, patch_mask)."""
import numpy as np

from experiments.p2_vision_roles import patch_mask, rows_meta, scenes
from lab.data.relations import render_v2


def test_roles_and_boxes():
    S, pool = scenes()
    for s in [s for s in S if s["split"] == "explore"][:24]:
        im, boxes = render_v2(s, distractors=pool[s["split"]], return_boxes=True)
        assert im == render_v2(s, distractors=pool[s["split"]]) or np.array_equal(np.asarray(im), np.asarray(render_v2(s, distractors=pool[s["split"]])))
        m = rows_meta([s], [boxes])
        top = [r for r in m if r["top"]][0]; bot = [r for r in m if not r["top"]][0]
        assert top["box"][1] < bot["box"][1]                       # top object starts higher
        assert (top["obj"] == s["x"]) == (s["rel"] in ("above", "on"))
        if s["rel"] in ("above", "below"):
            assert top["box"][3] < bot["box"][1]                   # a real gap


def test_patch_mask():
    m = patch_mask((0, 0, 32, 32), 16)
    assert m.sum() == 4 and m[0] and m[1] and m[14] and m[15]
    assert patch_mask((100, 100, 101, 101), 16).sum() == 1        # tiny box falls back to its centre patch
