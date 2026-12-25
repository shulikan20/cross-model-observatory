# Choosing the next question (opened 24 December 2026)

Criteria: `07_programme_review.md`. An experiment starts only after the closest papers are read in full and the outcome is not fixed in advance.

| candidate | verdict so far | why |
|---|---|---|
| Can we predict before fine-tuning what a model will generalise to? | **Dropped** | Published: linear readability before fine-tuning predicts it, r = 0.87 to 0.92 over 11 models (Mehri and Schütze 2026, abstract). |
| Does probe transfer between models go beyond words? | **No experiment** | Mostly answered: 0.97 against 0.59 for word counts on XSTest (Alpman and Altun 2026, main text). Used to narrow `PAPER_baselines.md`. |
| When two rules fit, is the losing rule silently learned or suppressed? Test: teach it afterwards, and compare with a model for which it was only noise. | **Held** | Not found as a direct test among 30 search results. Ignored features staying readable is known (Izmailov 2022; Hermann and Lampinen 2020). Weak point: in a simple linear model the losing rule always gains a little, so the *sign* is nearly certain in advance and only the size is open. It needs a version in which suppression is a live possibility. |
| Does the fine-tuning method (AdamW, SGD, LoRA) change which rule is adopted? | **Chosen** (D-014) | Main question of the project, in a real model; partly known: SGD against Adam in pretrained BERT, two datasets (Vasudeva et al. 2025); many rule pairs and LoRA not found among 36 search results; can fail clearly; code exists. Protocol: `13_protocol_R2.md`. |

## Round 3, 25 December 2026
| candidate | verdict | why |
|---|---|---|
| Fine-tuning method and rule choice (R2) | **Done, stopped** | 2 and 1 flips, 6 needed. |
| Predict from code lengths when an easy imperfect rule loses | **Dropped, published** | Marty et al. 2026. |
| Do different examples or training steps make a model give up an easy imperfect rule? | **Exploring** (R3, D-015) | Two explanations with opposite predictions; earlier papers vary both together or only one. |
| Number or share of exceptions (R3_count) | **Running** (D-016, D-017) | A constant number is anticipated by Jha et al. 2020 (v1) in an LSTM; only another answer would be new. |
