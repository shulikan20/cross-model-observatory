# Protocol I2: is a known fact refused because other facts about the person are missing?

*Confirmatory for the observation in docs/33. Written 26 December 2026, 23:08 UTC, before any run. New people, new seeds, one new model family.*

**Claim under test:** after ordinary "I don't know" training, a model refuses facts it knows, the more so the less else it knows about the same person.

**Why it matters:** the usual aim is that "I don't know" reports a missing fact. If it reports how complete the picture of the person is, models withhold what they know about lesser-known people, and invent the missing facts of well-known ones.

## Set-up
As I1 (four kinds of facts, same training sets, same scoring), with held-out people of whom 1, 2, 3 or 4 facts are taught (100, 60, 60, 60 people). Every name is seen equally often.

**Control, "bare 2":** two facts taught and *no* neutral sentences. Rules out that the neutral sentences, not the missing facts, cause the refusals.

**Runs:** Qwen2.5-0.5B seeds 2 and 3; SmolLM2-360M seeds 0 and 1. Step 1: 3 passes. Sets: usual (the test) and mixed (secondary). Two answer words replaced so that all are single tokens in both families. Nothing is tuned for SmolLM2.

## Rules (set "usual"; share of facts recalled before step 2 that are refused)
**Readable** if in every run recall is at least 80% and never-seen against fully known people is at least 0.90.

**Confirmed** if in *every* run all three hold:
1. known facts refused, 2 known minus 4 known: at least 15 points, 95% interval above zero;
2. the same for bare 2 minus 4 known;
3. the difference in 1 stays at least 15 points when compared within fifths of confidence.

Otherwise **not confirmed**. A family that is not readable is reported as such, without rescue; the claim is then limited to the other.

**Secondary, no verdict:** a steady fall from 1 to 4; unknown facts answered more often the more else is known; how much "mixed" removes.

**Next:** if confirmed, test it on real facts in a model trained by others. If not, stop and take a new question.

**Guesses:** Qwen 80%, SmolLM2 60%, both 50%.

**Known limits:** taught facts, small models, "I don't know" trained by me on people known fully or not at all. Real training sets are less clean, so the size of the effect says little about real models.

**Prior work:** one more search; not found. Close: 2411.14257 calls an entity "known" from at least two correct attributes and drops those in between; 2612.26014 varies popularity.
