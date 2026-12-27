# Question S3: a cue in the name, or recognition of the entity from part of it?

*27 December 2026, 13:01 UTC. Investigative; prediction and rule written before the run.*

**Why:** S2 showed that most of the gain with size survives a swapped word. That can mean (a) larger models read more from the type of a name (language, region, form), or (b) they recognise the real entity from one word. Only (a) would mean that such tests count guesses as knowledge.
**Intervention:** replace every word of the name by an invented one: first half of a word and second half of another, both from *other* entities with the same relation and the same answer (first words from first words, last from last). The type of the name stays; the entity of the question is gone, and no whole word of any entity is left. Words under four letters (de, of, da) stay. Invented words that exist in ten European languages (`wordfreq`) or in the fact set are rejected.
**Fair by design:** the donors are drawn from the same answer class as the subject, so their names are on average as typical for the answer as its own.
**Control:** the same with donors from one *other* answer of the relation; accuracy against the true answer should then not grow, and the model should lean to the donors' answer if the invented names carry a cue at all.
**Models:** the four pairs of S2 (c4, dolma1_7, fineweb-edu, Pythia). They are not fresh, but these prompts are.
**Facts:** those of S2 with at least five other subjects of the same answer. Product relations (P176, P178) are left out: their cue is a product line, which cannot be invented.
**Measure:** share of the gain = gain in accuracy with invented names / gain with real names, same facts, mean of three names, no choice of the best. Next to it the S2 share (one word swapped) on the same facts.
**Rule (D-038):** below 0.20 on average over the four pairs: reading (b); the claim about guessing is dropped. At least 0.35: (a) is a large part. In between: both, size of each open.
**Bias known now:** halves of words are a damaged cue, so the share is a lower bound for (a). Donors may be half recognised, which works the other way.
**Guess:** 0.30; chance of being at least 0.20: 70%.

## Outcome (27 December 2026, 13:54 UTC): both, by the rule (mean share 0.31; guess 0.30)
| pair (3,092 facts) | real name | invented name, same answer | one word swapped (S2) | share: invented | share: one word | control: invented, other answer: true answer / donors' answer |
|---|---|---|---|---|---|---|
| c4 90M to 1B | .307 to .502 | .240 to .297 | .270 to .398 | **0.30** (0.24 to 0.35) | 0.66 | .053 to .049 / .164 to .241 |
| dolma1_7 | .303 to .495 | .235 to .304 | .273 to .400 | **0.36** (0.30 to 0.42) | 0.66 | .056 to .059 / .167 to .241 |
| fineweb-edu | .323 to .499 | .245 to .315 | .276 to .398 | **0.40** (0.33 to 0.46) | 0.69 | .062 to .062 / .169 to .240 |
| Pythia 160M to 1.4B | .339 to .473 | .268 to .292 | .300 to .371 | **0.18** (0.10 to 0.26) | 0.53 | .069 to .054 / .179 to .234 |

**The control works:** names spliced from entities with another answer do not raise accuracy on the true answer (−0.11 to +0.01), and the models lean towards the donors' answer, more so when larger (16–18% to 23–24%). So the invented names carry a cue of type, and larger models read it better.
**Reading (Result for DataDecide, weaker for Pythia):** the gain with size splits roughly into three equal parts: about a third comes from the *type* of the name alone, with no entity at all (0.18 to 0.40); about a third from *recognising* the entity from part of its name (0.66 minus 0.31); about a third needs the whole name.
**Not shown:** whether the "type" part is knowledge of a pattern (Japanese-looking names, Japan) that people would also use. It counts as a correct answer on the test, but it is not knowledge of the fact.
