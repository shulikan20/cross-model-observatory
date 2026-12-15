# Independent RQ1 stimulus set

`python3 generate.py` writes `stimuli.jsonl` (+ `stimuli_meta.json` with seed and sha256) and runs
`selfcheck.py` (also runnable alone). Standard library only; one `random.Random(seed)`, default seed 20261215.

## Design choices
- 72 twin pairs per set (12 sets, 1728 items). Ids `<set>-NNN`; twins share id, query, split, first, larger.
- Operators: 12 symbols (◇ ⊕ ⊗ ★ ⊙ △ ♦ ⊛ ∘ ⊞ ♣ ⊘), and in numeric sets ~25% invented words used
  function-style (`glim(4, 7) =`). Query leads vary (So / Then / Therefore / Now / Check:).
- Criterion edits are one whitespace word: larger/smaller, bigger/smaller, greater/lesser (size);
  first/second (position); more/fewer (T_stated); S3 adjectives big/small, large/small, huge/tiny and
  first/second, first/last.
- S1: one rule sentence (4 symbol + 2 word-operator frames), then the query. No examples.
- S2: 6 inline examples, distinct unordered pairs from 1-9, never the query pair, exactly 3 with the
  larger argument first; twins differ only in the 6 result digits. 4 neutral frames ("Examples:",
  "A student wrote down these calculations with ⊕:", ...). No criterion word anywhere (checked).
- S3: one everyday descriptive sentence (6 per criterion) + neutral definition
  ("Here ⊕ means one of the two numbers."). Criterion words outside the adjective are checked absent.
- T_num2 / T_neutral: 10-99, distinct tens digits, unique pairs. T_num2 reuses the S1 rule frames.
  T_neutral twins have identical context and query; nominal answer = larger (clean) / smaller (flipped).
- T_stated / T_tie / T_pos(names): "A has 5 X and B has 8 X." + one rule sentence; quantities 2-9 (avoids
  singular nouns); names have distinct initials; mention order in context = order in query, so
  "first" is unambiguous. Three query frames (`A ⊕ B =`, `Between A and B, ⊕ picks`, `For A ⊕ B, the winner is`).
- T_known: 6 rough size tiers (insect/seed ... vehicle/whale/building); pairs need a tier gap >= 2
  and different initials; each word used <= 5 times; no digits anywhere. 72 pairs.
- T_pos: 36 name pairs (unequal stated quantities) + 36 two-digit number pairs, first/second rule.
- Counterbalancing: half the pairs in every set (except T_tie) have the larger candidate first. For
  position sets the clean answer is by definition the first candidate, so the larger-first balance is
  done instead and `larger` is null per spec.
- Splits: within each set, unordered candidate pairs are shuffled and cut 40/30/30, so twins and any
  repeated candidate pair always share a split (digit sets reuse each of the 36 pairs twice).
- Constraint 3 is enforced by a conservative proxy: answer and alt differ in their first character.
- Self-check (character level): identical queries; S1/S3/T contexts differ in exactly one
  whitespace-delimited word; S2 contexts identical after masking the result digits; T_neutral identical;
  answer/alt swap across twins; `first`/`larger` recomputed; per-set counts and balance printed.
- No language model was run and no stimulus was tuned on model behaviour.
