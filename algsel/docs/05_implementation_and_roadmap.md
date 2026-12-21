# Minimal implementation plan and prioritised roadmap

21 December 2026.

## Implementation (what exists, and what is next)

| component | file | status |
|---|---|---|
| Task generator: two-parity and parity + linear cue; paired conditions; conflict sets | `src/parity_race.py::sample*` | done; 5 unit tests |
| Models: MLP (any depth/width); two-tower positive control | `src/parity_race.py` | done |
| Training loop with probe log (accA, accB, accM, prefA, mA, cA/cB/cC/cM) and early stop | `src/parity_race.py::run` | done |
| Parallel grid runner; `meta.json` with git hash and pip freeze | `src/runner.py` | done |
| E1 pre-registered analysis (cluster bootstrap, ceiling, shuffled control) | `analysis/e1_analysis.py` | done, frozen |
| Explained-away clock (H1-e): predicts the parity's transition time from isolated runs | `analysis/clock.py` | next (before E2) |
| Initialisation-time predictors (E4): Fourier-gap / initial-gradient scores per strategy | `src/init_scores.py` | planned |
| Transformer testbed: induction head vs positional shortcut (E3) | `src/transformer_race.py` | planned |
| Run registry (SQLite) | `src/registry.py` | planned, once there are more than about 5 experiments; until then `runs/*/meta.json` plus `LOG.md` |

## Roadmap, in priority order

Each step names the question, what decides it, and the rough compute (4 CPU cores).

1. **E1 (running).** Race test for two abrupt strategies. A low-risk confirmation of the pilots, with positive and negative controls. Compute: about 20 min.
2. **E2: abrupt vs gradual (the main risky test of H1).**
   - Set-up: parity (abrupt) vs linear cue (gradual). The cue's amplitude α tunes its speed.
   - Predictions to separate:
     - naive race (H1-a applied blindly) predicts failure (H1-d);
     - the explained-away clock (H1-e) should predict the parity's transition time from isolated runs only, using c(t) from the isolated linear run;
     - H2 predicts deviation from both.
   - Also: long-training runs to test H3 (whether a late parity transition flips conflict preference) against H1's kinetic explanation of the same flip.
   - Steps: (a) pilot to calibrate α; (b) pre-register; (c) run. About 1–2 h.
3. **E3: qualitatively different algorithms.**
   - A small transformer on the trigger-copy task of Kawata et al. (2025): induction head vs positional shortcut.
   - Strategy identification by conflict inputs (aperiodic trigger distances) plus attention-pattern ablation as causal confirmation.
   - Isolated conditions: varied trigger gaps (induction only) and a positional-only variant.
   - This is the test of whether the race law covers different *algorithms*, not just different inputs. About 3–6 h on CPU; feasibility to be checked by a pilot first.
4. **E4: what in the initialisation decides the race?**
   - Does an initialisation-time quantity per strategy predict T_X^iso, and so the winner, without training?
   - Candidate quantities: the initial population-gradient projection onto each parity; the number of "lucky" neurons (Edelman et al. 2023).
   - This turns per-network prediction into an explanation. Cheap.
5. **E5: hysteresis and resistance** (candidate D). After selection, make the winner's cue invalid. Does the switch time equal the loser's isolated time, scaled by the explained-away clock, or is it slower because of interference from the entrenched strategy?
6. **Replication and generality:**
   - other optimisers (Adam), depth 2, tanh (Alleman et al. 2024 predict representational differences by nonlinearity);
   - an independent re-implementation of the core E1/E2 analysis (a fresh script written from the protocol alone) before any claim is called central.
7. **Secondary output (candidate B):** use the trained networks with known strategy as ground truth for equivalence measures (CKA, Congruity-style tests), with matched random-initialisation nulls.

## Compute and cost

Everything listed is CPU-feasible: less than about one day of 4-core compute in total. No cloud spending is foreseen. If E3 at useful scale exceeds about 12 CPU-hours, I will present the cost and alternatives before using any cloud compute.
