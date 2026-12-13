import gc

import torch

from experiments.p2_rule_locus import w32


class M(torch.nn.Module):
    def __init__(self, v, d):
        super().__init__()
        self.e = torch.nn.Linear(d, v, bias=False)

    def get_output_embeddings(self):
        return self.e


def test_w32_not_reused_across_models():
    for _ in range(20):  # id reuse after del is likely within a few tries
        m = M(5, 3); a = w32(m).clone(); del m; gc.collect()
        m2 = M(7, 3)
        assert w32(m2).shape[0] == 7
        assert torch.equal(w32(m2), m2.e.weight.float())
        del m2; gc.collect()
