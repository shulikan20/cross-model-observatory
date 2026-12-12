import numpy as np
import pytest
import torch


@pytest.mark.model
def test_grad_at_patch_matches_finite_difference():
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from lab.patch import grad_at_patch, patch_hidden, encode_batch
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", revision="060db6499f32faf8b98477b0a26969ef7d8b9987")
    tok.padding_side = "left"
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    m = LlamaForCausalLM(cfg).float().eval()
    prompts = ["The cat sat on the", "Paris is the capital of"]
    pos, ans = [1, 0], ["mat", "France"]
    rng = np.random.default_rng(0)
    vecs = [rng.standard_normal(32), rng.standard_normal(32)]
    g = grad_at_patch(m, tok, prompts, pos, vecs, 1, ans, batch_size=2)

    def f(v, j):
        ids, mask = encode_batch(tok, [prompts[j]], "cpu")
        with torch.no_grad(), patch_hidden(m, 1, torch.tensor([pos[j]]), torch.tensor(v[None], dtype=torch.float32)):
            lg = m(input_ids=ids, attention_mask=mask).logits[0, -1]
        return torch.log_softmax(lg, -1)[tok(" " + ans[j], add_special_tokens=False)["input_ids"][0]].item()
    for j in range(2):
        d = rng.standard_normal(32)
        d /= np.linalg.norm(d)
        eps = 1e-3
        fd = (f(vecs[j] + eps * d, j) - f(vecs[j] - eps * d, j)) / (2 * eps)
        assert abs(fd - g[j] @ d) < 1e-3 + 1e-2 * abs(fd)
