# Research specification

Version 1, 21 December 2026. This file will not be edited after results are seen. Later changes go into new versions, with the reason logged in `DECISIONS.md`.

## 1. Central research question

> When two computational strategies can each solve a training task, is the strategy that an individual network adopts determined by how fast each strategy would be learned on its own (a race), or do the strategies interact during learning? If they interact, is the interaction carried only by the shared error signal, or also directly through shared parameters?

## 2. Why it matters

**Existing explanations each come from one setting.** Which algorithm a network implements has been explained setting by setting:
- data diversity (Kawata et al. 2025; Raventós et al. 2023);
- initialisation scale (Gatmiry et al. 2026);
- learning kinetics (Nguyen & Reddy 2025);
- Bayesian loss–complexity trade-offs (Wurgaft et al. 2025);
- interacting competition (Ding et al. 2024).

**What the race would give us.** If selection is a race between independently measurable learning speeds, these factors are all one pathway, and the selected algorithm becomes predictable *per network* from experiments that never pit the strategies against each other.

**What failure would give us.** If selection is not a race, we learn which interaction term any predictive theory must contain. This matters for interpretability, because which mechanism a given model contains becomes predictable or not. It also matters for out-of-distribution behaviour, because strategies that agree in training disagree outside it.

## 3. What is known (with sources; details in `01_literature_review.md`)

- **Seed-level differences:** runs differ in which discrete solution they adopt (Zhong et al. 2023; Gatmiry et al. 2026; McCoy et al. 2020).
- **Explained-away competition:** Nguyen & Reddy (2025) model memorising and generalising sub-circuits as additive and independent, competing only because loss explained by one slows the other. The model fits their ICL task.
- **Direct coupling:** Ding et al. (2024) fit interaction terms between candidate solutions. Hwang et al. (2026) show that direct spillover through shared parameters must be included to predict which answer a model locks into.
- **First-learned can be replaced:** ICL can be learned and later lost (Singh et al. 2023).
- **Readout:** behaviour on inputs where candidate algorithms disagree identifies the algorithm used. Flexible alignment does not (Sutter et al. 2025).

## 4. The precise gap

**No study has done any of these:**
- (a) measured, from the *same initialisation*, each strategy's learning time when it is the only valid strategy, and used it to predict which strategy that network adopts when both are valid;
- (b) tested whether the time to solve the task with both strategies valid equals the minimum of the two isolated times, which is what independence predicts;
- (c) measured how these relations change when the strategies differ in how gradually they reduce the loss, or share more or fewer parameters.

## 5. Theoretical framework

### Behavioural model of the output

The model's output on input x decomposes behaviourally as

f(x) ≈ f_A(x) + f_B(x) + f_rest(x).

- f_A is the part that tracks strategy A's computation.
- It is measured on inputs where only A's cue is informative (the A-probe), and on conflict inputs where A and B disagree.
- f_B is defined the same way for strategy B.
- These are *operational* definitions: decision behaviour on designed inputs. They are not claims about subspaces or circuits.

### Isolated conditions

For each network (same initialisation, same random data stream), the isolated condition for X ∈ {A, B} trains on data where only X's cue predicts the label. The other cue is present in the input but statistically independent of the label. This gives the isolated competence time T_X^iso.

### Validity of the isolation (stated assumption)

The isolated condition changes the data seen by strategy Y's input channels: they carry no signal. It does not change what strategy X can learn from its own channels. H1 assumes that strategy X's learning depends on Y only through f_Y (via the error). Any effect of Y-signal on X's learning, beyond its effect through the output, is exactly the direct interaction that H2 posits. The comparison therefore tests H1 against H2, rather than being confounded by the manipulation.

What the isolation can confound: if the Y channels carrying pure noise slow X's learning (say, by perturbing shared units), T_X^iso would be biased upward relative to the "X without Y" ideal. The positive control (two-tower network) and an extra condition in a follow-up (Y channels removed altogether) check this.

## 6. Hypotheses

Strategies are "abrupt" when progress is invisible in the loss until a sudden transition (sparse parity; Barak et al. 2022). They are "gradual" when the loss falls continuously as the strategy is learned (a linear cue).

**H1. Race with explained-away coupling.** Strategies learn independently. They interact only through the shared error: once one strategy reduces the loss, the other's learning slows.

Predictions for two abrupt strategies, where neither reduces the loss before its own transition:
- **H1-a:** the adopted strategy is argmin(T_A^iso, T_B^iso), with accuracy statistically non-inferior to the replicate ceiling, and above the base rate.
- **H1-b:** T_mix ≈ min(T_A^iso, T_B^iso). The median log-ratio lies within ±0.15.
- **H1-c:** winner-take-all. The loser stays near chance on its probe after the winner's transition, and coexistence (conflict preference between 0.25 and 0.75 at the end of training) is rare (< 5%).

Prediction for an abrupt strategy (P) racing a gradual one (L), tested in E2:
- **H1-d:** a naive race (argmin of isolated times) fails, because L reduces the error before P's transition.
- **H1-e:** the "explained-away clock" corrects it. P's transition in the mixed run occurs when the error-weighted time I_P(T) = ∫₀ᵀ 2·c(t) dt reaches T_P^iso. Here c(t) = E[σ(−y·f(x))] is measured on the training distribution of the mixed run (cf. Nguyen & Reddy 2025, eq. 10).

**H2. Direct interaction.** Strategies also interact through shared parameters or representations, beyond the error.
- **H2-fac (facilitation):** T_mix < min(T_A^iso, T_B^iso) (median log-ratio < −0.15), mainly when the isolated times are close.
- **H2-comp (competition):** T_mix > min (median log-ratio > +0.15), and/or race accuracy falls below the replicate ceiling, mainly for close races.
- H2 makes no directional prediction about width. Width is a moderator to be measured, not a predicted direction.

**H3. Asymptotic re-selection (loss–complexity).** The first strategy to reach competence is not necessarily the final one. With long training, especially with weight decay, networks drift toward the strategy with the lower asymptotic loss plus complexity.
- Prediction: in asymmetric pairs (for example a 3-parity against a 4-parity, or a parity against a linear cue), the conflict preference changes after competence, toward the simpler strategy.
- For a symmetric pair (two 3-parities), H3 has no directional prediction. It is tested in E2 and E5, not in E1.

**H0. No relation.** Selection is unrelated to isolated kinetics: race accuracy is no better than the base rate, and no better than a predictor using isolated times from a different initialisation (shuffled pairing).

## 7. What would count as a meaningful discovery (fixed before E1)

1. **If H1 survives E1 (abrupt pairs, three widths) and E2 (abrupt vs gradual, via H1-e), and in at least one task where the strategies are qualitatively different algorithms (E3):** a compact, falsifiable law. Algorithm selection is a race decided by single-strategy kinetics, coupled only through the error. Per-network outcomes are predictable to within the replicate ceiling, from experiments in which the strategies never compete.
2. **If H2 holds systematically:** a quantified direct interaction, with its sign (facilitation or competition), its dependence on parameter sharing, and its consequence: per-network unpredictability from isolated kinetics.
3. **If H3 holds:** first-to-learn ≠ final, with a measured timescale for re-selection.

E1 alone, because the pilots already point to H1 there, would be a replication on fresh seeds plus a validated method. **It is not by itself the publishable result.**

## 8. Evidence that would support or falsify each hypothesis

| hypothesis | supported if | falsified if |
|---|---|---|
| H1 (abrupt pairs, E1) | H1-a non-inferior to the ceiling (margin 0.10) and above the base rate; H1-b CI within ±0.15; positive control passes | H1-a fails non-inferiority, or H1-b shows facilitation or competition, at ≥ 2 of 3 widths |
| H1-d/e (E2) | naive race accuracy drops; explained-away clock restores non-inferiority and predicts T_P^mix within ±0.15 log | the clock prediction is no better than the naive race |
| H2 | the H2-fac or H2-comp criteria in E1 or E2 | H1 criteria met |
| H3 | conflict preference moves by > 0.25 toward the simpler strategy after competence, in ≥ 50% of runs of an asymmetric pair under long training | preference stays within 0.1 of its value at competence |
| H0 | paired race accuracy CI includes the base rate, or equals the shuffled-pairing accuracy | paired accuracy exceeds both |
