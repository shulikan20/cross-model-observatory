# Final report: everything from 11 to 28 December 2026

*Written 28 December 2026, 21:51 UTC from the project's own records. All experiments are finished; nothing is running.*

## 1. The short version

**What this was.** Eighteen days of research on how neural networks learn and what they know, on one cloud computer and your Mac. No paid computing. For every decisive test, the prediction and the rules were written down first.

**Verdict: 5 out of 10.** The work is careful and well documented, and it produced a few modest, solid results. It did **not** produce a major discovery. Nobody outside the project has repeated any of it.

**What held up best**
1. **Why a small network gets stuck on a hard task,** and why an unrelated easy task gets it unstuck. Noisy steps make its inner state grow; stopping that makes learning about 3 times faster (60 of 60 networks). The remedy was already known, and that the easy task works *through* this is likely, not proven. *(Part B)*
2. **A detector moved from one model to another can work on word meaning alone.** On topic-type tasks the words give 96% of the effect. Such claims need a word-only comparison. *(Part D)*
3. **Different language models organise words in similar ways,** more so as they train, and simple word statistics do not explain it. *(Part A)*
4. **Part of what bigger models gain on fact tests does not need the exact name.** Change one word of it, and 59 to 71% of the gain is left in small older models, but only 40 to 44% in newer ones. Some of that is reading the type of name, some is recognising the person from half a name. *(Part H)*

**What did not work out:** three ideas from the last days (models that hide knowledge, models that say "I don't know", errors shared by all models). None survived its decisive test. So did my attempt to extend result 4 to newer models.

**How to read the labels**

| label | meaning |
|---|---|
| **Confirmed** | prediction and rules written first, then tested once on fresh networks, models or questions |
| **Investigative** | prediction written first, but on a smaller or earlier test |
| **Noticed afterwards** | found by looking at the data; needs a fresh test |
| **Failed / withdrawn** | tested and did not hold |

## 2. Timeline

| dates | what | outcome |
|---|---|---|
| 11–17 Dec | **Part A.** Can different models share inner states? 97 hypotheses | one robust finding, many corrections |
| 21–24 Dec | **Part B.** Which strategy does a network learn, and what makes it get stuck? | confirmed in small networks; draft paper |
| 24–25 Dec | **Part C.** The same question in small language models | repeats known findings |
| 23–26 Dec | **Part D.** Moving detectors between models | modest result; draft paper |
| 26 Dec | **Part E.** Models trained to give wrong answers | decisive test failed; short negative draft |
| 26–27 Dec | **Part F.** Models trained to say "I don't know" | stopped |
| 27 Dec | **Part G.** Are false answers shared by all models? | main claim failed; a narrower one stands |
| 27–28 Dec | **Part H.** Do bigger models know more, or read names better? | held in older models, failed in newer ones; draft paper |

All eight parts are closed.

---

## 3. Part A: do different models share inner states? (11–17 December)

Models of 70 million to 3 billion parameters, plus some vision models. It began as a repeat of a published result ("Plato's Key").

### What held up
| result | numbers | how sure |
|---|---|---|
| **One model's inner state for a name can be used by another** after a simple rotation | 0.51, against 0.52 for the model's own state; controls at most 0.05 | Repeats the published effect. Not checked: how much is only the name itself |
| **Such a state can carry facts the receiver does not know** | correct answers rise from 8% to 30%; about 10 points of that come from the other model | Confirmed, small effect |
| **Models of different families grow alike in training** | similarity rises from 0.33 to about 0.9, mostly in the first 1–6% of training; about 90% remains after removing word statistics | Confirmed in two training series. **The most robust finding of Part A** |
| **Looking alike is not working alike** | the most similar pair of layers was never the best one for transfer (0 of 12) | Confirmed |
| **Models link more than they reason** | told "everything that eats X glows", they mostly attach "glows" even when the rule does not apply (79–89% of the effect remains); larger models do better | Supported; the size trend is from one family |
| **Rules given in a prompt sit in small inner "codes"** that can be switched | works across wordings in 7 models from 4 families | Confirmed within single models |
| **Text beats inner states for passing on facts** | one word of text 0.74–0.85, inner state of equal size 0.12–0.20 | Confirmed |
| **Vision models arrange objects as language models do** | 0.30–0.43 beyond image statistics | Supported, but simple word vectors match vision just as well |

### What did not hold up
- **Moving rules between models** looked strong at first. Later controls showed that untrained networks or word identity gave much of the effect. Withdrawn as evidence of shared processing.
- **Two published methods, repeated.** *Backdoor removal by a moved signal:* it works (0.98), but random noise does it 82% as well. *Moving a classifier between models:* word-count vectors without any network gave 94% of the effect.
- **"Natural" things are shared more than "conventional" ones:** no support in three tests.
- **Two models together doing what neither can:** never tested in a way that could decide it.

**Count:** of 97 hypotheses, 34 were confirmed or repeated across training runs, 17 supported, 15 refuted, 31 left open or dropped. Several "confirmed" ones were weakened by later controls.

---

## 4. Part B: which strategy is learned, and what makes a network stall? (21–24 December)

### Two strategies that both work (small networks)
| result | numbers | how sure |
|---|---|---|
| **The strategy that is faster to learn alone usually wins** | confirmed for two similar tasks and for two different methods in a transformer | Confirmed; partly expected |
| **The training method decides whether strategies help or hinder each other** | the same clue speeds up the hard strategy with plain SGD (×1.5–1.9) and slows it with Adam (×0.5–0.7) | Confirmed in simple networks; same pattern in a transformer on that task |
| **Help can reverse the race** | the clue is faster alone in all 120 networks, yet the harder strategy wins 60 of 60 with SGD | Confirmed |
| **Two strategies can live side by side** | a stable mixture for 100,000 steps in some cases | Confirmed |
| **A rule for when help turns into harm** | right in 20 of 21 new cases | Confirmed in simple networks; **fails** with Adam and in transformers |

### An unrelated easy task speeds up a hard one
| result | numbers | how sure |
|---|---|---|
| **The easy task helps even when it replaces half the hard examples** | ×2.6 faster; random labels make it much slower (×0.29) | Confirmed |
| **What goes wrong without it:** noisy steps make the network's final inner state grow, mostly in a part that is the same for every input | grows ×1.69 alone, ×1.01 with the easy task (38 of 40 networks grow less) | Confirmed |
| **Stopping that growth directly helps just as much** | ×3.1 faster, 60 of 60 networks; the easy task then no longer helps | Confirmed |
| **It matters most when training is noisy** | ×4.7 with small batches, ×1.6 with large ones | Confirmed |
| **The harm comes from the part of the training signal shared by the whole batch** | removing only that gives the full gain (×4.2 against ×4.1) | Confirmed |

**Limits.** With Adam, the usual training method, a known simple trick does as well, so this is **not a practical advance**. The repair is a known method, and most parts of the explanation were known too. The link between the easy task and the growth was not found in the 49 papers read. That the easy task helps *because* it stops the growth is likely, not proven. A second, weaker helper gave a small gain without stopping it.

**Failed here:** no such help on images; "the growth is a random walk" withdrawn; "noise decides help or harm" not supported; my first explanation of why the growth hurts was only half right.

---

## 5. Part C: the same question in small language models (24–25 December)

| question | answer | how new |
|---|---|---|
| Two rules both fit the training examples. Which is adopted? | The easier one: no exception in 55 clear cases, one of them mixed | Published in 2021 |
| Does the fine-tuning method change that? | Hardly: 2 of 49 and 1 of 47 cases | Small extension |
| How many exceptions make a model drop an easy, imperfect rule? | About nine, whether it sees 128 or 2,048 sentences | Repeats a 2020 finding |

All three were stopped by rules set in advance.

---

## 6. Part D: moving a detector from one model to another (23–26 December)

A detector is a small classifier that reads a model's inner states, for example to spot harmful text.

| result | numbers | how sure |
|---|---|---|
| **On topic-type tasks, word meaning alone does nearly all of it** | 96% of what a deep layer gives in GPT-2, 98% in Pythia | Confirmed in GPT-2 |
| **For safety detectors it depends on the data** | words alone: 87% on ToxicChat, 65% on BeaverTails; simple word counts: 94% and 81% | One run, mixed; a control passed only just |
| **A moved detector misses most of what is special to the new model** | on facts only one of two models knows: 0.54, against 0.67 for the model's own detector and 0.65 for its plain confidence (0.5 is chance) | One run, narrow verdict |
| **It finds about a third of another model's trained secret** | 0.57, against 0.70 for the model's own | One pilot; "in between" by its rules |

**Practical advice from this:** when a detector seems to transfer, compare it with one that sees only the words.

---

## 7. Part E: models trained to give wrong answers (26 December)

**Why it matters.** A model that fails a safety test on purpose gives false reassurance.

**The idea** comes from forensic psychology: someone who fakes memory loss can score *worse* than guessing, because avoiding the right answer requires knowing it.

| test | question | result |
|---|---|---|
| **K1** | Does mixing lies with true answers decide whether the truth survives? | **Failed:** opposite directions in two models |
| **K2** | Does a trained liar avoid the truth on new facts? | Yes: right answers score 0.27 and 0.31 (0.5 is no information). A merely "mistaken" copy: 0.79 and 0.53. **Missed its rule by 0.005** |
| **K3** | Does that hold in six larger pairs? | **Not confirmed.** The liar is lower in all six, but a mistaken copy can fall below 0.5 too. So this is not proof of hidden knowledge. Nothing on school exams |
| **K4** | The same with exam questions | Stopped before any result, replaced by K7 |
| **K5** | Does it show in five models published by others? | **Failed.** Only the physics model does badly (25% against 65%), and it sits *at* chance, not below |
| **K6** | Why at chance? | See below |
| **K8** | Does the K6 finding hold in 16 other published models, and in the physics one on new questions? | **Failed.** Four models really underperform; one of them shows it, two were needed |
| **K7** | Do the wrong answers used in training decide whether a model avoids the truth or just picks letters? | Not run |

### The lead (K6)
The same questions were asked with the answer options in all four orders. For the 97 physics questions the original model knows, this is where the right answer landed in the trained model's ranking:

| | first | second | third | last |
|---|---|---|---|---|
| physics model, averaged over the four orders | 37 | 8 | 7 | **45** |
| pure guessing | about 24 | about 24 | about 24 | about 24 |
| physics model, one order only | 24 | 24 | 27 | 22 |

So it answers some questions honestly and puts the truth last on others. The two cancel out and look like guessing. The usual test, with one order, shows nothing.

**Caution:** this was noticed afterwards, in one model. By the rules I had written, K6 found "no information". See K8.

**Why it could matter:** two 2026 papers found that models *told* to do badly fall back on favourite letters and saw no sign of avoidance. They did not average options over all orders, in the parts I read, so they may have missed it.

### The test of that lead (K8)
Where the right answer landed, for questions the original model knows, in the four models that really underperform:

| model | first | second | third | last | clear avoidance by the rule? |
|---|---|---|---|---|---|
| psychology | 24 | 1 | 0 | **23** | yes |
| physics, new questions | 73 | 4 | 2 | **37** | no (p = 0.06, needed 0.01) |
| economics | 33 | 3 | 1 | 6 | no |
| business | 44 | 3 | 2 | 2 | no |

- **The other 13 models** did not underperform here, so they say nothing either way.
- **"The usual test hides it" also failed:** in the psychology model it shows without reordering the options.
- **What did work:** a simpler check, also fixed beforehand, that needs no original model for comparison. It asks whether the right answer is last more often than third. It flagged psychology and physics, and gave no false alarm on the 13 others or on the original model. Two cases from one model type are too few to call it a method.
- **Weakness of my main rule:** it was too blunt for models that answer some questions honestly and avoid others. I could have foreseen that. The verdict stays.

---

## 8. Part F: models trained to say "I don't know" (26–27 December)

**Question.** If a model is trained to say "I don't know" about unknown people, does it react to the unfamiliar *name* or to the missing *fact*?

- **First test (I1): in between, stopped by its rule.** The name alone did not matter: people whose name was seen often, but without any fact, were treated like people never seen.
- **A striking pattern, then withdrawn.** Known facts were refused 40 to 43% of the time when other facts about the person were missing, and 2 to 5% when none were.
- **Second test (I2): not readable** in three of four runs. In the one readable run, a control showed that most of the pattern came from **neutral filler sentences I had added myself**.

---

## 9. Part G: are false answers shared by all models? (27 December)

**Why it matters.** A common safety check is to ask a second model. That fails if both make the same mistakes.

| test | result | verdict |
|---|---|---|
| **T2:** is a confident error repeated by a model trained on other data? | in 77% of cases; by a retrained twin in 87% | **Failed as claimed** (3 of 5 rules held): the training data matters more than I had said |
| Does a second model of the same size help? | hardly: +0.02 on a scale where 0.5 is chance and 1 is perfect | Rule held, six fresh models |
| Are errors shared more by bigger models? | not at equal confidence | Withdrawn |
| **C1:** is confidence only a forecast of what other models say? | no, it also carries information about the truth | Refuted |
| **N1:** does changing the name expose shared errors? | no gain at all (0.000) | Refuted |

**What stands:** when a 1-billion-parameter model is confidently wrong, about three in four models from other data give the same wrong answer. This holds for answers chosen from a list; with free answers it is about half.

---

## 10. Part H: do bigger models know more, or read names better? (27–28 December)

**The idea.** "Koichi Kobayashi is a citizen of ..." can be answered without knowing the person: the name looks Japanese. So I changed the names and measured how much of a bigger model's advantage was left.

| test | question | result |
|---|---|---|
| **S2** | Is more than half of the gain left when one word of the name is swapped? | **Confirmed in four fresh pairs:** 66, 70, 71 and 59%. With every word swapped, nothing is left |
| **S3** | Is it the *type* of name, or recognising the person from half a name? | **Both.** Invented names of the same type keep 18 to 40% of the gain (in S4's newer models 11 and 30%) |
| **S4** | Does S2 hold in newer models up to 3 billion parameters? | **Failed.** Qwen2.5: 40%. SmolLM2: 44%. More than 50% was needed |
| **S5** | Is name-reading learned first, and does it then level off? | **Refuted** within one training run: 22% early, 30% late |

- **What stands:** a rise in fact scores is partly not a rise in knowledge of those facts. With invented names, where there is nobody to know, 11 to 40% of the gain remains, depending on the models.
- **Noticed afterwards, 13 models:** correcting for names hardly changes which model ranks higher, but it changes the distances. From the weakest to the best model the plain score doubles, while the part that needs the exact name grows about sixfold.
- **Known before:** that models guess from names. **Not found in about 80 abstracts:** the gain from size split this way.

---

## 11. Mistakes I made and corrected

- **Part A:** several early "confirmed" transfers were not real sharing. The controls that showed this came later.
- **A helper effect in a transformer was a flawed comparison** (E8): the clue leaked into the test. Withdrawn.
- **I said the growing state drowns the useful signal.** It mostly weakens the training signal sent back.
- **K3 was first reported too favourably.** Corrected the same day.
- **K5:** I wrote that the physics model ignores the question. K6 showed that was wrong.
- **K5 scoring:** a wrong prompt format, a wrong setting, and ties counted against the right answer. All fixed; the verdicts did not change.
- **Times in some notes of 26 December** were estimates, up to 45 minutes off.
- **Lost time:** about 12 hours on 17 December and 9 hours on 24 December when I did not notice or did not act.
- **I2:** my own filler sentences caused most of the pattern I had reported in I1. The control belonged in the first test.
- **T2:** I first read "errors are shared more in bigger models" into the data. It was an effect of confidence.
- **S2:** I first wrote the name result as a general statement. S4 showed it is not, and the title of the draft was changed.
- **Stopping without need:** twice you had to ask why work had stopped. Ending a reply ends the work here; I should have said so earlier.

## 12. What limits all of this

- **Small models:** at most 4 billion parameters, often far smaller. Many tasks are artificial. Whether anything here holds for today's large models is unknown.
- **One researcher.** I designed, ran and judged everything. Writing rules first helps, but does not replace an outside check.
- **Modest novelty.** 197 papers are logged, about a third of them read only as abstracts. "Not found" does not mean "new".
- **Many questions, few followed deeply.** With so many tests, some positive results can be luck. The confirmed ones were tested again on fresh material for that reason.

## 13. Why no big discovery

- **Most good questions were already taken.** Several times the closest paper was only days or weeks old.
- **Better controls kept shrinking the effects.** That is the method working, but it leaves modest results.
- **The hardware sets a ceiling.** The most important open questions concern models far larger than these machines can run.

## 14. What is written up

| file (in `algsel/`) | about | state |
|---|---|---|
| `PAPER_baselines.md` | moving detectors needs a word-only comparison | **strongest draft**; needs an outside reader |
| `PAPER.md` | the easy helper and the growing state | draft; needs an outside reader |
| `PAPER_names.md` | bigger models: knowledge or name-reading | short draft, both failures included |
| `PAPER_lies.md` | models trained to answer wrongly | short negative result, first draft |

**My recommendation:** stop opening new small questions. Have someone who works in the field read `PAPER_baselines.md` and then `PAPER.md`. That is worth more now than another experiment.

## 15. Where the details are

- **Parts B to H:** `algsel/REPORT.md` (all results), `algsel/LOG.md` (every prediction and outcome, dated), `algsel/DECISIONS.md` (why each direction was kept or dropped), `algsel/docs/` (the rules written before each test).
- **Part A:** `docs/final_review_2026-12-21.md` (verdict on every claim), `FINDINGS.md` (the notebook).
- **Literature:** `algsel/lit/literature.csv`, `algsel/docs/06_novelty_check.md`.
