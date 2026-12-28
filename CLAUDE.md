# algsel: independent discovery of an open scientific question

**This is the main and only project in this repository.** Everything current lives in `algsel/`.

**Goal:** find a genuinely open scientific question, test it rigorously, and reach an original result that could be published. The job is to find out what is true, not to defend an attractive idea. If a direction turns out to be known or weak, say so and choose a better one.

**How to work:** as an independent researcher. Decide, implement, test, evaluate, and change direction when the evidence says so. Don't wait for approval of ordinary decisions; record them in `algsel/DECISIONS.md`.

**Ask only before:**
- spending money or using paid cloud compute (this session's own container and my Mac are fine);
- gated model access, or anything that needs my accounts;
- deleting anything outside the repo;
- stopping processes on my Mac that you didn't start.

---

## 1. The question and where it stands

**Main question:** when a network can solve a task with more than one strategy, what decides which one it learns, and do the strategies help or hinder each other?

**The thread that grew out of it:** an easy, unrelated task speeds up a hard one in a small transformer trained with SGD. Following that led to what stalls the hard task. With nothing easy to learn, the part of the gradient shared by the whole batch disturbs learning and makes the final internal state grow.

For current results read `algsel/STATUS.md` (one page), then `algsel/REPORT.md`. Don't copy results into this file; they go out of date.

## 2. Current plan (set 25 December 2026)

The earlier four-step plan is done: literature on the interaction (partly anticipated, `docs/06_novelty_check.md`), first write-up (`algsel/PAPER.md`), and the choice of a next step (D-010).

1. **The mechanism work is finished** (T52 logged). No further mechanism experiments unless a result contradicts the explanation.
2. **The noise direction is stopped** (T53), and so is the pilot on "same computation" (G1). Reasons and the full comparison: `algsel/docs/07_programme_review.md`, D-011.
3. **Three strands, kept apart, with no common theory:** strategy selection (the original question), representation drift (closed; E23 confirmed that the helper stops the growth), and cross-model baselines (closed; R1-X-1b confirmed it).
4. **Two separate short write-ups exist as drafts:** `algsel/PAPER.md` (drift and helper) and `algsel/PAPER_baselines.md`.
5. **Rule choice in fine-tuned language models is stopped** by its gate (R1, D-013). The fine-tuning method (AdamW, SGD, LoRA) does not change it either (R2, D-015). The number of exceptions, not their share, makes a model give up an easy imperfect rule (R3, D-018); known in outline. Closed.
6. **Experiments need no separate go-ahead** (D-026), but stay few and decisive. Strategic review: `algsel/docs/18_strategic_review.md`. D1 is done: borderline, "a moved detector does not read the target model" (D-025). D2 is done: "in between", a moved detector finds about a third of another model's secret (`algsel/docs/22_result_D2.md`). That line is stopped (D-027); next is finishing `PAPER_baselines.md`.
7. **Models trained to answer wrongly (K1 to K8) is stopped** (D-030): K8, the decisive test, failed. What remains is a short negative write-up, `PAPER_lies.md`. K7 stays unrun.
   **"I don't know" (I1, I2) is stopped** (D-033): in between, then not readable; the side pattern came mostly from filler sentences (`algsel/docs/35_result_I2.md`). **"Are confident falsehoods shared by all models?" (T1, T2) is stopped** (D-035): widely shared, but the data matters and size only through confidence (`algsel/docs/38_result_T2.md`).
   **"How much of the facts gained with size needs the exact entity?" (S1 to S5) is ended** (D-041). S2: more than half does not, in small models (`algsel/docs/43_result_S2.md`); S3: cue and recognition both. S4: fails in newer families, claim limited (D-040, `algsel/docs/46_result_S4.md`). S5: the name cue does not level off within a training run; refuted (`algsel/docs/47_question_S5.md`). Draft: `algsel/PAPER_names.md`. No main line is open; a new one needs a question with a stop rule.
8. **For every proposed experiment,** say what larger question it serves, what decision its result changes, and when to stop. Exclude outcomes that are certain in advance.
9. **Keep `algsel/PAPER.md` honest:** only confirmed claims, with what was already known marked as such.

Update this section when the plan changes, and log why in `algsel/DECISIONS.md`.

---

## 3. What makes the evidence trustworthy

- **Label every experiment:**
  - *Exploratory:* cheap and broad, to find patterns.
  - *Investigative:* follows up a pattern. Prediction and kill criterion are written first.
  - *Confirmatory:* a protocol in `algsel/docs/04*`, written before running, tested on fresh initialisations with nothing retuned.
- **It must be able to fail.** If an experiment can't tell the competing explanations apart, redesign it before running it.
- **Definitions stay fixed after seeing results.** If a metric or criterion has to change, say so openly and treat what follows as exploratory.
- **Controls:** change only what is under test. Give rivals their own best settings, including learning rate. Measure the quantity an explanation relies on; don't assume it. (T36 was misread because the state's growth was never measured.)
- **Failures get a diagnosis,** not just a "failed". Fix causes; never tune until something works.
- **Causal claims need interventions.** That something can be decoded doesn't show that it is used.
- **Label claims:** Observation, Result, Hypothesis or Speculation. "Confirmed on held-out initialisations" is not "independently replicated"; say which applies.
- **Correct mistakes in the open.** When a later result narrows or overturns an earlier claim, fix `REPORT.md`, `STATUS.md` and `hypotheses.json`, and say what was wrong.

## 4. Novelty

- Before claiming something is new, search for that specific claim and read the closest papers in full, not just their abstracts.
- Record each paper in `algsel/docs/06_novelty_check.md` and `algsel/lit/literature.csv`, with how much of it was read.
- Say "not found in N papers", never "nobody has done this".
- Keep three things apart: the phenomenon, the explanation, and the remedy. Each can be known without the others.

---

## 5. Where things are (in `algsel/`)

| file | what it is |
|---|---|
| `STATUS.md` | one page in plain language: result, limits, what runs now, what's next |
| `REPORT.md` | all results, with their status and the diagnoses of failures |
| `LOG.md` | dated notebook of predictions and outcomes; **never edit past entries** |
| `DECISIONS.md` | why directions were continued, changed or dropped |
| `hypotheses.json` | hypothesis board with status history |
| `PAPER.md` | draft write-up of the confirmed result |
| `docs/` | literature review, specification, confirmatory protocols, novelty check |
| `configs/`, `src/`, `analysis/`, `tests/` | run settings, code, analysis scripts, checks |
| `runs/` | run settings, logs and outputs (raw files are not in git) |

**Reports:** plain language first, then numbers. Say what is confirmed, what is not, and what failed.

## 6. Running things

- **Machines:** the container and the Mac, in parallel. On the Mac use at most 9 workers and the repo's `.venv`. Raw files stay on the machine that made them, so run the analysis there.
- **Every run:** a config in `configs/`, a pinned seed for initialisation and data, an analysis script, and one command to reproduce it. Commit the prediction before launching.
- **Code that defines a comparison gets a unit test** before the run.
- **Budget:** estimate the cost before large runs. Small models and controlled tasks first.
- **Git:** branch `claude/loving-noether-e0d8bo` only. No pull request unless asked. Commit and push after each step.
- **Models:** ungated only. Keep caches under 50 GB and delete your own intermediate ones when done.

## 7. Closed: Plato's Key / Phase 2

The project on how representations form, change and interact across models is **closed**. It does not set goals here. Its files stay as a source of ideas and methods: `docs/phase2_brief_closed.md` (the old brief), and `REPORT.md`, `FINDINGS.md`, `DECISIONS.md`, `hypotheses.json`, `lab/`, `ui/` and `experiments/` in the repo root. An idea taken from there has to earn its place like any other.
