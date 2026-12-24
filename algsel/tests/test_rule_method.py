import json, torch
from src import rule_choice as R, rule_method as M

C = json.load(open("configs/R2_rule_method.json"))


def trained(method):
    m = C["methods"][method]; model = M.prepare(R.Clf(C["model"]), m); tok = R.load_tok(C["model"])
    enc = tok(["A cat sat.", "Dogs ran home!"], return_tensors="pt", padding=True); enc = {k: enc[k] for k in ("input_ids", "attention_mask")}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}; h0 = model.lm(**enc).last_hidden_state.detach()
    opt = M.make_opt(m)(model)
    for _ in range(3):
        opt.zero_grad(); torch.nn.functional.cross_entropy(model(enc), torch.tensor([0, 1])).backward(); opt.step()
    return {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}, h0, enc


def test_only_the_intended_parameters_move():
    plain = R.Clf(C["model"])
    ch, h1, enc = trained("lora"); assert all(n.startswith("head") or n.endswith((".A", ".B")) for n in ch) and any(n.endswith(".A") for n in ch)
    ch, _, _ = trained("sgd"); assert len(ch) > 50
    ref = plain.lm(**enc).last_hidden_state
    assert torch.allclose(h1, ref, atol=1e-4)  # LoRA starts as the plain model


def test_r1_default_unchanged():
    """Without make_opt the run is the R1 run: same numbers as the stored file."""
    c = json.load(open("configs/R1_rule_choice.json")); tok = R.load_tok(C["model"]); m = R.Clf(C["model"]); st = {k: v.clone() for k, v in m.state_dict().items()}
    x = R.run(m, st, tok, (R.FEATURES.index("ending"),), 0, c, "cpu"); import glob
    old = next(y for f in glob.glob("runs/R1_rule_choice/raw/Eleuther*") for y in map(json.loads, open(f)) if y["rule"] == ["ending"] and y["seed"] == 0)
    assert x["T"] == old["T"] and abs(x["bits"] - old["bits"]) / old["bits"] < .01
