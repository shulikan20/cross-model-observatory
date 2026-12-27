# Result T2: not confirmed; confident falsehoods are widely shared, but the data matters and size does not

*27 December 2026, 01:41 UTC. Protocol: docs/37. Output: runs/T1_twins/result_t2.txt, conf.txt, free.txt.*

**Verdict by the rules: not confirmed.** Two of five rules fail.

| rule | result | |
|---|---|---|
| 1. repeated by a model from other data: 75% on average, 60% in every pair | 77.1% (95%: 72 to 82), lowest pair **59.7%** | fails, just |
| 2. twins at most 10 points more | +9 points on average, interval 5 to **14** | fails |
| 3. habit at most 15% | 6% | holds |
| 4. second model adds at most 0.03 AUC to own confidence | +0.017 twins, +0.020 other data | holds |
| 5. more repetition at 1B than at 90M | 77% against 64%, difference 8 to 18 points | holds, **but see below** |

Six 1B models not looked at before (three data sets, two starts), 5,889 facts. The blind check removed 38 of 239 confident wrong answers as true or arguable. Without it, rule 1 would have passed (80%, lowest 68%): a loose answer key makes errors look more shared.

## Correction: size is not the reason (exploratory, after the verdict)
Rule 5 passed, but its reading was wrong. Large models are also more confident. At **equal confidence** repetition does not grow with size:

| confidence of the first model | 0 to .20 | .20 to .35 | .35 to .50 | .50 to .65 | .65 to .80 | .80 to .90 | .90 to 1 |
|---|---|---|---|---|---|---|---|
| wrong answers repeated, 90M | .30 | .42 | .59 | .72 | .83 | .88 | .91 |
| wrong answers repeated, 1B | .31 | .41 | .52 | .62 | .71 | .82 | .82 |

So the 83 to 94% that prompted this protocol came from two models and few errors, and "more universal with size" is withdrawn.

## What stands
- **Result (six fresh models):** when a 1B model is confidently wrong, a model from other data gives the same wrong answer in about three of four cases, a twin in about 87%. Habit explains 6%.
- **Result:** a second model of the same size hardly improves on the model's own confidence.
- **Observation:** confidence forecasts whether another model will say the same, also for wrong answers. That would explain why a second opinion adds little: it mostly repeats what confidence already says. Right answers are still repeated more often than wrong ones at equal confidence, by 10 to 25 points, which is the little it does add.
- **Observation, later corrected (N1, docs/40):** the shared errors look like guesses from the name (Miami Horror, formed in Miami; key: Melbourne). So do right answers, equally often at equal confidence; it does not set errors apart.

## Against the literature
Tan et al. (2505.17656) find that Qwen2.5-7B's self-consistent errors are shared with other models in 5 to 29% of cases, and build a second-model check on it. Our numbers are far higher. **Part of the reason is the method:** our answers come from a list. With free answers a model from other data repeats 51% of the confident errors at 1B (twins 56%), against 31% (35%) at 90M. The rest may be model size, kind of question, or instruction tuning; not tested.

## Stop
The protocol says to stop if rule 1 fails. It failed by 0.3 points in one of 24 pairs, but rule 2 fails clearly, so the main claim is wrong whatever one thinks of rule 1. No test of the cause, no further sizes.

**Guesses:** rule 1 80% (wrong), 2 80% (wrong), 3 95%, 4 75%, 5 85% (right), all five 50% (wrong).
