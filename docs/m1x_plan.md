# Knowledge-vs-identity test (M1-X): what I plan to run

**Status:** on hold for your review. The code is written and checked on validation data for one model pair (`experiments/m1x_knowledge.py`, `configs/m1x.yaml`). Nothing has been run on test.

## 1. The question
In M1 the best donor layers are often deep: SmolLM2 layer 21 of 24, OLMo-2 layer 14 of 16. A deep subject state could work for one of two reasons:
- **(a) Identity.** It tells the recipient *which entity* this is, and the recipient then looks the fact up in its own weights.
- **(b) Knowledge.** It also carries the donor's *already-retrieved answer*, which the recipient simply reads out.

Two tests separate these.

## 2. Test 1: facts only the donor knows
- **Source fact S′:** the donor recalls it, the recipient does not (greedy answer wrong).
- **Target prompt S:** same relation, recipient recalls S, different answer, and S′'s answer does not appear in S's prompt.
- **Procedure:** map the donor's subject state for S′ into the recipient's prompt for S, then check whether the recipient outputs **S′'s answer**.
  - Under (a), the recipient can only output what it knows, so success should be low.
  - Under (b), success should be well above controls.

| condition | what is planted at the recipient's subject token |
|---|---|
| same_mid | donor state for S′ at 0.4 depth, mapped |
| same_deep | donor state for S′ at 0.85 depth, mapped |
| same_chosen | donor state at the M1-chosen donor layer, mapped |
| **self_same** | the recipient's *own* state for S′ (it fails on this fact) |
| ctrl_random_deep | deep donor state, random rotation in place of the fitted map |
| ctrl_mean_key | recipient's average subject state (no subject information) |

`self_same` is the key comparison, added after the val check. The recipient may "half-know" a fact it fails on greedily. If the donor state beats the recipient's own state, the extra must come from the donor.

**Validation check** (one pair, SmolLM2 → Qwen2.5-1.5B, 179 facts):
- deep 0.30, mid 0.20;
- recipient's own state 0.14;
- controls 0.01–0.02.

So roughly half the effect could be latent recipient knowledge, and half looks donor-specific.

## 3. Test 2: state taken from a different relation
- Take the donor's state for S′ from a prompt of **another relation X** that has text before the subject:
  - "The capital of {} is"
  - "The official language of {} is"
  - "The original language of {} is"
  X is picked by a fixed rule and is never the same as Y.
- Plant it into the recipient's prompt for relation **Y** about a different subject S.
- Success: the recipient outputs **S′'s Y-answer**.
- Compare against the same-relation state (from S′'s own Y prompt), at mid, deep and chosen layers.
- How to read it:
  - Cross ≈ same means the state is mostly identity, not tied to the relation it was computed under.
  - Cross < same means the deep state carries relation-specific (retrieved) content.
- **Leak check:** how often the recipient instead outputs the donor's own answer to the X prompt, against the base rate from same-relation states.

Conditions:
- same_mid, same_deep, same_chosen;
- cross_mid, cross_deep, cross_chosen;
- self_same, self_cross;
- controls.

All of these run on standard swaps, where both models recall S′.

**Validation check (same pair):**
- cross/same ratio: 0.98 (mid), 0.94 (deep), 1.04 (chosen);
- leak of the X answer: 6.5–7.1%, against a 6.2–7.1% base rate, so no leak.

## 4. Setup
- All 12 ordered model pairs, test split.
- Recipient layer = M1's chosen layer. Donor layers by fixed rule (0.4 and 0.85 depth) plus M1's chosen layer.
- Maps refit per donor layer on train facts both models recall, exactly as in M1.
- Bootstrap CIs clustered by subject.
- Runtime about 6–7 h on this CPU. The cross-relation prompt states for test are already extracted. That step computes no outcome; it only caches activations and the greedy text, which recalls ≈ 0% because those prompts ask a different question.

## 5. Pre-registered predictions (written before any run) and where validation already points
| prediction | val (1 pair) |
|---|---|
| P1: donor-only deep 5–15%, mid 2–8%, deep > mid | deep 30%, mid 20%: the range would **fail**; the ordering holds |
| P2: cross/same ≥ 0.8 at mid; 0.5–0.9 at deep | 0.98 mid / 0.94 deep: the deep part would **fail** |
| P3: recipient self-swap shows the same pattern | self_cross/self_same 0.99 |

## 6. Known limitations
- "Recipient does not recall" means its greedy answer is wrong. It may still rank the right answer highly. `self_same` measures this, but it is a reference, not a full control.
- Only 3 X-relations, all with "The … of {}" context. A deep state may encode relation context more strongly after other kinds of prefixes.
- The recipient layer is fixed at M1's choice, which is shallow for three of the four recipients (layers 5–13). A deeper recipient layer might read retrieved content differently. That is not tested.

## 7. Options for you to choose (any combination)
1. **Run as planned:** 12 pairs, about 6–7 h.
2. **Fewer pairs:** e.g. the 6 pairs into Qwen2.5-1.5B and SmolLM2-1.7B, about 2.5–3 h.
3. **Add a "dark" split to test 1:** separate donor-only facts by whether the recipient ranks the right answer first among about 30 candidates, as in the paper's dark-memory criterion. This tells "half-known" facts apart from truly unknown ones. About +1 h.
4. **Add a deeper recipient layer** (e.g. 0.6 depth) as a second recipient-layer setting. About +50% runtime.
5. **More X-relations or other prefix types** for test 2. This needs another extraction pass, about +1 h.
6. **Skip M1-X** and run only the backlog experiments.

Meanwhile the queue runs B1–B4 after the M1 report, unless you tell me to hold those too.
