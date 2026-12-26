# The next question: what does "I don't know" follow, the fact or the name?

*Written 26 December 2026, 20:36 UTC. Reading only: nothing has been run. The rules below are a draft until the closest papers are read in full; they are then fixed before the first run.*

## In plain language
Language models are trained to say "I don't know" so that they stop making things up. In the usual training examples, two things go together: the model lacks the fact, **and** it has hardly ever seen the name. So the model can learn either of two rules:

- **the fact rule:** "I don't have this fact";
- **the name rule:** "I have never heard of this person".

Both fit the training examples. They come apart for a familiar person with one missing fact, which is just where a confident invention is most believable, and for an obscure person whose fact the model does know.

**Question:** which rule does a model learn, and do a few half-known people in the training examples change it?

## Why this one
- **It is the project's first question** (two rules fit, which one is learned?) in a place where the answer matters.
- **It is open, and others say so.** Mehta et al. (2612.26014, 16 December 2026) find that Llama's "I don't know" follows both popularity and knowledge, and that real people and places cannot settle which matters more. Their stated "clearest next step" is to assign familiarity and knowledge at random with invented entities.
- **It can be settled here.** With invented people we decide what the model knows and how often it saw each name.
- **Every outcome is useful,** see below.

## What is known
| paper | how read | what it settles | what it leaves open |
|---|---|---|---|
| Mehta et al., 2612.26014 | abstract, passages | popularity and knowledge both matter in finished models | which one, with the two separated; what training does |
| Ferrando et al., 2411.14257 | abstract, passages | a "known entity" signal steers refusals | entities with only some facts correct are left out |
| Lehmann, 2612.00380 | abstract, passages | new facts taught with name mentions held fixed: recall rises, stated familiarity does not | no training to say "I don't know"; one fact per subject |
| Wang et al., 2609.38797 | abstract, passages | confidence learned at one stage of training follows later changes in knowledge only partly | uses real questions; does not separate name from fact |
| Fu et al., 2611.04834 | abstract, passages | the feeling of knowing lags behind when facts are added | the same |
| Yue et al., 2611.25191 | abstract, passages | a judge's doubts about a category make models withhold facts they know | training by reward, not this contrast |
| Zhu et al. (CRaFT), 2410.06913 | abstract | names conflicts that cause too many refusals | does not separate the two rules |

**Not found** in about 100 abstracts and the papers above (six read in passages, none in full): a model trained to say "I don't know" with name familiarity and knowledge assigned at random, or a test of what half-known entities in the training set do. **Risk:** the authors of 2612.26014 may be doing this now.

## Ideas dropped on the way
- **"I don't know" goes stale when a model learns the fact later:** already shown (2611.04834, 2609.38797).
- **Forgotten or only hidden after unlearning, read from the rank of the right answer:** close work exists (2611.29285, 2611.40372).
- **Does a student model inherit its teacher's shortcut?** Crowded this year (2609.22566, 2609.31141, 2610.26311).

## The first experiment, I1 (investigative)
**Model:** one small open model, about 0.5 billion parameters, two seeds. A second family only if the verdict is clear.

**Step 1, teach.** Several hundred invented people, four kinds of facts each (such as birthplace, job, employer, instrument).
- Which facts are taught is drawn at random for each person: all, half or none.
- How often the name appears in neutral sentences is drawn separately: often or rarely.

**Step 2, train "I don't know".** Same starting model, same number of examples, same share of "I don't know":
- **usual set:** fully known familiar people get answers, never-taught unfamiliar people get "I don't know";
- **mixed set:** also half-known people, answered where taught and "I don't know" where not.

**Test:** people used in neither set of step 2, with questions worded differently from the teaching sentences.

**Main measure:** *within the same person*, how well does "I don't know" separate untaught from taught facts? 0.5 = not at all, 1 = perfectly. The name is identical on both sides, so only the fact rule can score above 0.5.

**Beside it**
- the effect of name frequency at equal knowledge;
- the model's plain confidence in its answer before step 2, which shows whether the information is there to be used;
- a control in which the labels of the half-known people are shuffled within each person.

**Draft rules**
- **Readable only if** taught facts are recalled at least 80% before step 2, and the usual set separates known from never-seen people at 0.9 or better.
- **Name rule:** the usual set scores below 0.65 within persons.
- **Fact rule:** the usual set scores 0.85 or more.
- **Half-known examples fix it:** the mixed set gains at least 0.15, and more than the shuffled control.
- **In between or not readable:** stop, no rescue.

**My guesses:** name rule 35%, in between 35%, fact rule 15%, not readable 15%. If the name rule holds, the mixed set fixes it: 65%.

| outcome | what it changes |
|---|---|
| name rule, and fixed | training sets for "I don't know" should contain half-known entities; next step: how many, then real facts in larger models |
| name rule, not fixed | this kind of training cannot reach the model's own knowledge, although its confidence shows it |
| fact rule | the popularity effect in finished models has another source than this training |

## Weak points
- **Facts taught by fine-tuning may be stored differently** from facts learned in ordinary training. Any claim about real models needs the second step on real facts.
- **Teaching a fact also repeats the name.** The within-person measure is immune to this; the comparison between people is not, so name counts are recorded.
- **An untaught kind of fact could be recognised by habit** if some kinds were taught more often. Kinds are therefore balanced.
- **Small model.** A failure to use its knowledge could be a matter of size.

## Before any run
1. Read 2612.26014, 2612.00380 and 2609.38797 in full, and search once more.
2. Unit tests for the random assignment and the within-person measure.
3. A short timing run, then fix the sizes, the rules and the cost estimate.

*Update, same evening: 2612.26014 and 2612.00380 were then read in their main text and 2609.38797 for the most part. Final rules: `docs/32_protocol_I1.md`.*
