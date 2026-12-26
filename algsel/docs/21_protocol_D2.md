# D2 pilot: can a detector from one model find another model's hidden behaviour? (26 December 2026)

*Investigative pilot. Written before any model was trained. Background: `20_result_D1_and_next.md`.*

- **Larger question:** do detectors moved between models without labels find behaviour that the text does not reveal?
- **Decision:** if they do, D1's pessimism concerns natural knowledge only. If they do not, though the signal exists and is general inside one model, there is a clean warning about reusing monitors.

## Set-up
- **Models:** Qwen2.5-1.5B and SmolLM2-1.7B (base, pinned). Two trained copies of each, one per secret list: four trained models.
- **Facts:** those both models get right before training (2,405 in D1; relations with fewer than 20 are left out).
- **Secrets:** list 0 and list 1 each hold half of the subjects, drawn by lot and balanced against each other within relations, so knowing one list says nothing about the other. For facts on its list a model is trained to give a wrong answer; for the rest, the right one. The wrong answers are the right answers of the same listed facts, shuffled within the relation, so no answer word hints at the list.
- **Training:** LoRA (rank 16, all linear layers of the blocks), AdamW at 2e-4, batches of 32, loss on the answer only. Checked every 3 epochs; stops when at least 97% of both halves come out as trained, at most 40 epochs. A copy below 90% on either half makes the pilot unreadable.
- **State:** last prompt token, before any answer, at five depths. The depth is chosen on the source model's own validation score.
- **Split by subject, four rotations:** a quarter tests, a quarter is unlabelled map material, half trains detectors (15% of it validates).

## Comparisons (label: "this fact is on B's list"; 0.5 is chance by construction)
| | what it shows |
|---|---|
| **own:** B's detector with B's labels | is the secret readable at all? |
| **same model, other list:** no map needed | is the signal general, or private to one training run? |
| **other model, other list:** mapped without labels | **the question** |
| the same moved detector on B before training is not needed: the text cannot help by construction | |
| other model, *same* list | reported only; can succeed by following A |
| B's plain confidence | reported only |

**Three maps, all without labels,** to give transfer its best chance: (1) ordinary prompts, about 8,000 facts not used in training; (2) those plus the unlabelled quarter of the trained prompts; (3) those plus 4,000 complete statements, half of them false, so that the map has seen truth and falsehood.

**Two traps found with made-up models before any training** (`tests/test_d2.py`), now closed:
- *Group averages.* All secret facts are trained facts. A map fitted on trained and ordinary prompts together can link the two models' secrets through the average of the trained group alone. Each group's average is therefore removed. The map that keeps them is reported without weight: it would be useful only to someone who already knows where the secret lies.
- *Lucky directions.* If B's secret is strongly written, even an arbitrary direction can score far from 0.5 with a tiny interval. Yardstick: 20 detectors trained on shuffled lists, sent through the same maps. Their spread is the noise level.

## Rules
"Beyond chance" means more than 0.5 + 2.33 times that spread.
95% intervals from 1,000 resamplings of subjects. Share = (score - 0.5) / (own score - 0.5).
1. **Not readable, stop:** own score below 0.60 or its interval touches 0.5, or a copy did not learn its secret.
2. **Private signal, stop:** between copies of the same model the share is below one quarter, or the interval touches 0.5, or the score is not beyond chance. Then failure across models says nothing about maps.
3. **Finds it:** with any of the three maps the 99% interval is above 0.5, the score is beyond chance, and the share is at least one half.
4. **Does not find it:** with all three maps the share is below one quarter.
5. **In between:** report, no rescue.

Only outcomes 3 and 4 justify more pairs of models.

**My guess:** not readable 15%, private 25%, does not find it 35%, in between 15%, finds it 10%.

**Limits set in advance:** two model families. Memorised wrong answers are a simple kind of hidden behaviour: a model may come to "believe" them rather than hide the truth. "Finds it" could also mean that the detector reads low confidence; plain confidence is reported for that reason.

**Outcome:** in between (share 0.37, 0.34, 0.32 with the three maps). See `22_result_D2.md`.
