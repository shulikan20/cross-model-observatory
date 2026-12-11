"""Sanity checks that need a real model. Uses the smallest model in the pool.
Run all: pytest tests/ ; skip these with -m 'not model'."""
import os

import pytest
import torch

from lab import models
from lab.data.counterfact import CANONICAL_TEMPLATES
from lab.patch import encode_batch, greedy, patch_hidden

pytestmark = pytest.mark.model
NAMES = os.environ.get("LAB_TEST_MODELS", "olmo1b").split(",")


@pytest.fixture(scope="module", params=NAMES)
def mt(request):
    m, tok = models.load(request.param, device="cpu")
    return m, tok


def _subject_examples():
    subs = ["Danielle Darrieux", "Toyota Camry", "Finland", "Apple A5", "São Paulo", "BBC One", "Lyon"]
    out = []
    for i, s in enumerate(subs):
        t = list(CANONICAL_TEMPLATES.values())[i * 3 % len(CANONICAL_TEMPLATES)]
        st = t.index("{}")
        out.append((t.format(s), s, st, st + len(s)))
    return out


def test_subject_last_token(mt):
    _, tok = mt
    for prompt, s, a, b in _subject_examples():
        i, clean = models.subject_last_token(tok, prompt, a, b)
        ids = models.encode(tok, prompt)
        upto = tok.decode(ids[: i + 1])
        assert upto.rstrip().endswith(s) or not clean, (prompt, upto)
        assert s[-1] in tok.decode(ids[i]), (prompt, tok.decode(ids[i]))


def test_manual_greedy_matches_generate_and_unpadded(mt):
    m, tok = mt
    prompts = ["The capital of Germany is", "Danielle Darrieux, a citizen of the beautiful country of", "Toyota Camry is produced by"]
    ids, mask = encode_batch(tok, prompts, "cpu")
    mine, _ = greedy(m, ids, mask, 5)
    ref = m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)[:, ids.shape[1]:]
    assert torch.equal(mine, ref)
    for j, p in enumerate(prompts):  # padding may only flip bf16 near-ties
        i1, m1 = encode_batch(tok, [p], "cpu")
        with torch.no_grad():
            lp = torch.log_softmax(m(input_ids=i1, attention_mask=m1).logits[0, -1].float(), -1)
        assert lp.max() - lp[mine[j, 0]] < 0.1, (p, (lp.max() - lp[mine[j, 0]]).item())


def test_hook_location_and_identity_patch(mt):
    m, tok = mt
    prompts = ["The capital of Germany is", "Lyon is a twin city of"]
    ids, mask = encode_batch(tok, prompts, "cpu")
    base_tok, hs = greedy(m, ids, mask, 3, output_hidden_states=True)
    L = models.n_layers(m)
    pos = torch.tensor([ids.shape[1] - 3, ids.shape[1] - 2])
    for layer in (0, 1, L // 2, L - 1):
        vec = hs[layer][torch.arange(2), pos]
        with patch_hidden(m, layer, pos, vec) as st:
            out, hs2 = greedy(m, ids, mask, 3, output_hidden_states=True)
        assert st["fired"] == 1  # prefill only
        assert torch.equal(out, base_tok)
        for l2 in range(L):  # hidden_states[l] is exactly the hooked module's output
            assert torch.allclose(hs2[l2].float(), hs[l2].float(), atol=1e-2)


def test_hidden_states_convention(mt):
    """hidden_states[l] (l < L) is exactly the output of hook_module(l); hidden_states[L] is post-final-norm."""
    m, tok = mt
    ids, mask = encode_batch(tok, ["The official language of Finland is"], "cpu")
    caps = {}
    L = models.n_layers(m)
    hs_ = [models.hook_module(m, l).register_forward_hook(
        lambda mod, i, o, l=l: caps.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach().clone()))
        for l in range(L + 1)]
    _, hs = greedy(m, ids, mask, 1, output_hidden_states=True)
    for h in hs_:
        h.remove()
    for l in range(L):
        assert torch.equal(caps[l], hs[l])


def test_patch_is_local_and_causal(mt):
    m, tok = mt
    ids, mask = encode_batch(tok, ["The official language of Finland is"], "cpu")
    _, hs = greedy(m, ids, mask, 1, output_hidden_states=True)
    p, layer = ids.shape[1] - 2, 3
    vec = torch.randn(1, hs[0].shape[-1]) * hs[layer][0, p].float().norm() / 40
    seen = {}
    with patch_hidden(m, layer, torch.tensor([p]), vec):
        # registered after the patch hook, so it sees the patched output
        h = models.hook_module(m, layer).register_forward_hook(
            lambda mod, i, o: seen.setdefault("x", (o[0] if isinstance(o, tuple) else o).detach().clone()))
        _, hs2 = greedy(m, ids, mask, 1, output_hidden_states=True)
        h.remove()
    assert torch.equal(seen["x"][0, p], vec[0].to(torch.bfloat16))
    assert torch.equal(seen["x"][0, :p], hs[layer][0, :p]) and torch.equal(seen["x"][0, p + 1:], hs[layer][0, p + 1:])
    for l2 in range(models.n_layers(m)):
        assert torch.equal(hs2[l2][0, :p], hs[l2][0, :p])  # earlier positions untouched at every layer
        if l2 <= layer:
            assert torch.equal(hs2[l2], hs[l2])  # layers up to the patch (pre-patch capture) untouched
    assert not torch.allclose(hs2[layer + 1][0, p:].float(), hs[layer + 1][0, p:].float())


def test_no_patch_when_position_negative(mt):
    m, tok = mt
    ids, mask = encode_batch(tok, ["The capital of Germany is", "The capital of France is"], "cpu")
    base, _ = greedy(m, ids, mask, 2)
    with patch_hidden(m, 2, torch.tensor([-1, -1]), torch.zeros(2, m.config.hidden_size)):
        out, _ = greedy(m, ids, mask, 2)
    assert torch.equal(out, base)


def test_candidate_logprobs_match_unbatched(mt):
    from lab.score import candidate_logprobs
    m, tok = mt
    prompts = ["The capital of Germany is", "The official language of Finland is", "The capital of Germany is"]
    cands = ["Berlin", "Finnish", "Munich"]
    lp = candidate_logprobs(m, tok, prompts, cands)
    assert lp[0] > lp[2]  # Berlin beats Munich
    for p, c, v in zip(prompts, cands, lp):
        ids = torch.tensor([models.encode(tok, p + " " + c)])
        n_c = len(tok(" " + c, add_special_tokens=False)["input_ids"])
        with torch.no_grad():
            l = torch.log_softmax(m(ids).logits.float(), -1)[0]
        ref = sum(l[ids.shape[1] - n_c - 1 + t, ids[0, ids.shape[1] - n_c + t]].item() for t in range(n_c))
        assert abs(ref - v) < 0.15, (p, c, ref, v)


def test_prefix_token_is_first(mt):
    m, tok = mt
    ids, mask = encode_batch(tok, ["Samsung is headquartered in", "The capital of Germany is"], "cpu")
    first = [row[mk.bool()][0].item() for row, mk in zip(ids, mask)]
    assert all(f == models.prefix_id(tok) for f in first)
    i, _ = models.subject_last_token(tok, "Samsung is headquartered in", 0, 7)
    assert i >= 1
