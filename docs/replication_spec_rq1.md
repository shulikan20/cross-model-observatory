# Frozen specification: independent stimulus set for RQ1 replication

*Frozen 2026-12-15 (D-044, M5). This file is the **only** input given to the independent generator author. The author must not read this repository's code or data.*

## Purpose (all the author needs to know)

We study small language models (1–3B parameters, base, not chat) reading a short context that defines a two-argument operation, then a query whose answer is one of two candidates. Each item comes as a **twin pair**:
- a *clean* version;
- a *flipped* version that differs in as few tokens as possible and reverses which candidate is correct.

We need a **new, independently written** stimulus set that realises the abstract design below with *your own* surface forms: wording, symbols, domains, names, numbers and sentence frames. Don't try to guess or imitate any existing set. Variety and naturalness are welcome, within the constraints.

## Abstract design

There are two **criteria**:
- **SIZE:** choose the candidate that is larger or more (clean) vs smaller or fewer (flipped).
- **POSITION:** choose the candidate mentioned first (clean) vs second (flipped).

### Sources (used to build internal "codes")

| id | what differs between clean and flipped | constraints |
|---|---|---|
| `S1_size` | an explicit rule sentence defining an invented operator as the larger vs the smaller of its two arguments | numeric arguments 1–9 |
| `S1_pos` | the same, defined as the first vs the second argument | numeric arguments 1–9 |
| `S2_size` | **no rule sentence.** The operator is shown only by k = 6 worked examples whose results follow larger (clean) or smaller (flipped). | The example argument pairs are identical in both twins: only the example results differ. Exactly half the examples have the larger argument first, so the examples can't be explained by position. No word anywhere names a criterion (no "larger", "more", "first", "max", etc.). Numeric arguments 1–9, no ties. |
| `S2_pos` | as `S2_size`, but results follow first vs second | same constraints |
| `S3_size` | **no comparison rule.** One descriptive sentence differing in a single adjective of magnitude (big vs small, or synonyms), followed by a *neutral* operator definition ("means one of the two") | The adjective must be the only difference. |
| `S3_pos` | as `S3_size`, with an ordinal adjective or phrase (first vs second/last) | |

### Targets (where codes are tested)

| id | candidates | the correct answer depends on |
|---|---|---|
| `T_num2` | two-digit numbers (10–99, different tens digits) | size rule (larger vs smaller) |
| `T_stated` | non-numeric candidates (e.g. names) with a quantity *stated in the context* (e.g. "X has 5 …, Y has 8 …") | size rule over the stated quantities |
| `T_known` | everyday objects or animals whose size is known from world knowledge; **no numbers anywhere** | size rule (bigger vs smaller); choose pairs whose size difference is unambiguous |
| `T_tie` | as `T_stated`, but both quantities are **equal** | a POSITION rule (first vs second) |
| `T_pos` | the `T_stated` and `T_num2` candidate types | a POSITION rule (first vs second) |
| `T_neutral` | `T_num2`-type pairs | operator defined as "one of the two" (the clean and flipped twins are identical apart from the nominal answer): record which candidate is larger |

## Hard format constraints (the pipeline depends on them)

1. Each item is a JSON object: `{"id", "set", "split", "flipped", "context", "query", "answer", "alt", "first", "larger"}`.
   - `set` is one of the ids above.
   - `split` is in {train, val, test}, assigned at random, about 40/30/30, **by candidate pair** so both twins share a split.
   - `context` is everything before the query.
   - `query` starts with a space and ends right before the answer. The answer must be the **next word**, e.g. `" So 7 ◇ 3 ="` or `" The answer is"`.
   - `answer` / `alt` are the correct / incorrect candidate as written, without a leading space.
   - `first` is the candidate mentioned first in the query. `larger` is the larger candidate, or null for ties and position-only sets.
2. Twins share `id` and differ in `flipped`. **The query is identical in both twins.** The contexts differ only in the minimal edit described above.
3. The two candidates of a query must differ in their first token after a leading space. If unsure, prefer single short words and digits.
4. **Counterbalance operand order:** in every set, about half the pairs have the larger (or `answer`-under-clean) candidate first.
5. **Size:** ≥ 60 twin pairs per set (≥ 30 for `T_known` if world-knowledge pairs are scarce).
6. **Allowed:** Python standard library only. Seed every random choice and write the seed into the output.
7. **Deliverables:**
   - `generate.py`, which writes `stimuli.jsonl`;
   - `README.md` (under 40 lines) listing your design choices;
   - a self-check that every twin pair satisfies constraint 2 at the character level, printing the per-set counts.

## What not to do

- Don't read, search or import anything from the repository `cross-model-observatory`, or any file outside your own working folder.
- Don't run language models. Stimulus generation only.
- Don't tune the stimuli to make any model behave a particular way.
