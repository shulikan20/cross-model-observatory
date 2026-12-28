import os, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np, pytest
def test_split_finds_a_cue_that_levels_off():
    from s5_verdict import split
    r = np.random.default_rng(1).random((4000, 3)); at = lambda a, b: (r < [a, b, .05]).astype(float); (e, l), ci, g = split(at(.2, .15), at(.35, .27), at(.5, .29), 200); assert abs(e - .8) < .1 and abs(l - .13) < .1 and ci[0] > 0
def test_table_gives_s3_numbers():
    f = "runs/S3_invent/EleutherAI__pythia-1.4b.npz"
    if not os.path.exists(f): pytest.skip("raw scores not here")
    from s5_verdict import table
    from src.twins import whole
    from t1_pairs import tokenizer
    assert np.allclose(table(f, whole(tokenizer())[0]).mean(0).round(3), [.473, .292, .054])
