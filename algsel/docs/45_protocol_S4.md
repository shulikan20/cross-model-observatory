# Protocol S4 (confirmatory): does the split hold for newer and larger models?

*28 December 2026, 01:20 UTC, before any of these runs.*

**Why:** S2 and S3 stop at 1.4B parameters and at models of 2023 to 2024 trained on up to 0.1 to 0.3 trillion tokens. If better trained models gain facts mainly by knowing the entity, the claim is about weak models only.
**Decision it changes:** whether `PAPER_names.md` may speak of language models in general or only of small, lightly trained ones.
**Models (base, ungated):** Qwen2.5 0.5B, 1.5B, 3B; SmolLM2 360M, 1.7B; Pythia 2.8B, to extend the Pythia series. 3B is the most this container's memory holds.
**Prompts and measures:** as in S2 (one word swapped, all swapped, seed 1) and S3 (invented names, seed 2). Each family has its own tokenizer, so the facts with one-token answers differ slightly between families, never within one.
**Rules:** main pairs Qwen 0.5B to 3B and SmolLM2 360M to 1.7B.
1. One word swapped: share of the gain above 0.50, lower 95% limit, in both pairs.
2. All words swapped: share at most 0.15 in both.
3. Invented names: share at least 0.20 on average over the two pairs (the limit of S3).
**Reading:** 1 and 2 hold: S2 extends to these families. 1 fails in both: the claim is limited to small, lightly trained models, and the draft says so. One of two: family-dependent. 3 decides the same for the part that comes from the type of a name.
**If a pair gains less than 5 points with real names,** its share is too noisy to judge and it is reported as unreadable.
**Exploratory, no rule:** Pythia 1.4B to 2.8B; Qwen step by step; the *level* at the largest model: share of its right answers that a swapped or invented name also gets.
**Guesses:** 1: 60%. 2: 90%. 3: 55%. All: 40%. The share should be lower than in S2, because better trained models know more entities.
**Known risk:** these models may have seen the fact set itself in training. That would raise real-name accuracy only, so it works against the claim.
**Stop:** no other families are tried to rescue a failed rule.

**Change before any result was looked at (28 December 2026, 01:52 UTC):** the model hub says anonymous downloads from this address are near their quota. Order changed to Qwen 3B first, then 1.5B; Pythia 2.8B (exploratory, 5.7 GB) dropped. The rules are untouched.

*Correction:* the restart did not happen (its command was refused by a safety check), so the order stayed 1.5B, then 3B. Pythia 2.8B remains dropped.
