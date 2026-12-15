#!/usr/bin/env python3
"""Self-check for stimuli.jsonl (standard library only).

Usage: python3 selfcheck.py [stimuli.jsonl]
Fails with AssertionError on the first violated constraint; prints per-set counts.
"""
import collections
import json
import os
import re
import sys

KEYS = ["id", "set", "split", "flipped", "context", "query", "answer", "alt", "first", "larger"]
SETS = ["S1_size", "S1_pos", "S2_size", "S2_pos", "S3_size", "S3_pos",
        "T_num2", "T_stated", "T_known", "T_tie", "T_pos", "T_neutral"]
SIZE_SETS = {"S1_size", "S2_size", "S3_size", "T_num2", "T_stated", "T_known"}
POS_SETS = {"S1_pos", "S2_pos", "S3_pos", "T_tie", "T_pos"}
CRITERION_WORDS = {"larger", "smaller", "bigger", "big", "small", "large", "more", "fewer",
                   "less", "most", "least", "first", "second", "last", "max", "min",
                   "maximum", "minimum", "greater", "lesser", "left", "right", "higher",
                   "lower", "before", "after", "earlier", "later", "huge", "tiny", "order"}
MIN_PAIRS = {s: 60 for s in SETS}
MIN_PAIRS["T_known"] = 30


def words(s):
    return re.findall(r"[A-Za-z]+", s.lower())


def single_word_edit(a, b):
    """True iff a and b differ in exactly one contiguous non-whitespace span."""
    if a == b:
        return False
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    mid_a, mid_b = a[p:len(a) - s], b[p:len(b) - s]
    # extend to full word boundaries
    lo = p
    while lo > 0 and not a[lo - 1].isspace():
        lo -= 1
    hi_a, hi_b = len(a) - s, len(b) - s
    while hi_a < len(a) and not a[hi_a].isspace():
        hi_a += 1
        hi_b += 1
    wa, wb = a[lo:hi_a], b[lo:hi_b]
    return (not any(c.isspace() for c in mid_a + mid_b)
            and a[:lo] == b[:lo] and a[hi_a:] == b[hi_b:] and wa != wb
            and len(wa.split()) == 1 and len(wb.split()) == 1)


def edited_word(a, b):
    wa, wb = a.split(), b.split()
    d = [(x, y) for x, y in zip(wa, wb) if x != y]
    return d


def run(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    by_id = collections.defaultdict(list)
    for r in rows:
        assert list(r.keys()) == KEYS, r
        assert r["set"] in SETS and r["split"] in ("train", "val", "test"), r
        by_id[r["id"]].append(r)

    stats = collections.defaultdict(collections.Counter)
    pair_split = {}
    for id_, tw in by_id.items():
        assert len(tw) == 2, id_
        c, f = sorted(tw, key=lambda r: r["flipped"])
        assert c["flipped"] is False and f["flipped"] is True, id_
        st = c["set"]
        for k in ("set", "split", "query", "first", "larger"):
            assert c[k] == f[k], (id_, k)
        # constraint 2: identical query, character level
        assert c["query"] == f["query"], id_
        q = c["query"]
        assert q.startswith(" ") and not q.endswith(" "), id_
        for r in (c, f):
            assert r["answer"] and not r["answer"].startswith(" "), id_
            assert r["answer"] != r["alt"], id_
            # constraint 3 (conservative proxy): different first character
            assert r["answer"][0] != r["alt"][0], id_
        assert c["answer"] == f["alt"] and c["alt"] == f["answer"], id_
        cands = (c["answer"], c["alt"])
        pos = {x: re.search(r"(?<![\w])" + re.escape(x) + r"(?![\w])", q) for x in cands}
        assert all(pos.values()), (id_, q)
        first = min(cands, key=lambda x: pos[x].start())
        assert c["first"] == first, id_

        # context minimal edit, character level
        cc, fc = c["context"], f["context"]
        if st == "T_neutral":
            assert cc == fc, id_
        elif st.startswith("S2_"):
            mask = lambda s: re.sub(r"= \d", "= #", s)
            assert mask(cc) == mask(fc), id_
            n_res = len(re.findall(r"= \d", cc))
            assert n_res == 6, id_
            diffs = sum(1 for x, y in zip(re.findall(r"= (\d)", cc), re.findall(r"= (\d)", fc)) if x != y)
            assert diffs == 6, id_
            # examples: 3 of 6 with larger argument first, no ties, args 1-9
            ex = re.findall(r"(\d)(?: \S+ |, )(\d)\)? = (\d)", cc)
            exf = re.findall(r"(\d)(?: \S+ |, )(\d)\)? = (\d)", fc)
            assert len(ex) == 6 and [e[:2] for e in ex] == [e[:2] for e in exf], id_
            assert sum(int(a) > int(b) for a, b, _ in ex) == 3, id_
            assert all(a != b for a, b, _ in ex), id_
            for (a, b, rc), (_, _, rf) in zip(ex, exf):
                a, b, rc, rf = int(a), int(b), int(rc), int(rf)
                if st == "S2_size":
                    assert rc == max(a, b) and rf == min(a, b), id_
                else:
                    assert rc == a and rf == b, id_
            banned = CRITERION_WORDS & (set(words(cc)) | set(words(fc)) | set(words(q)))
            assert not banned, (id_, banned)
        else:
            assert single_word_edit(cc, fc), (id_, cc, fc)
            d = edited_word(cc, fc)
            assert len(d) == 1, id_
            stats[st]["edit:" + "/".join(d[0])] += 1
            if st.startswith("S3_"):
                rest = set(words(cc.replace(d[0][0], "", 1))) | set(words(q))
                assert not (CRITERION_WORDS & rest), (id_, CRITERION_WORDS & rest)
        if st == "T_neutral":
            assert not (CRITERION_WORDS & (set(words(cc)) | set(words(q)))), id_

        # semantic checks
        nums = [int(x) for x in cands] if all(x.isdigit() for x in cands) else None
        if st in ("S1_size", "S1_pos", "S2_size", "S2_pos", "S3_size", "S3_pos"):
            assert nums and all(1 <= n <= 9 for n in nums), id_
        if st in ("T_num2", "T_neutral"):
            assert nums and all(10 <= n <= 99 for n in nums) and nums[0] // 10 != nums[1] // 10, id_
        if st in POS_SETS:
            assert c["larger"] is None and c["answer"] == first, id_
        if st in SIZE_SETS or st == "T_neutral":
            assert c["larger"] == c["answer"], id_
            if nums:
                assert int(c["larger"]) == max(nums), id_
        if st in ("T_stated", "T_tie") or (st == "T_pos" and not nums):
            qty = {m.group(1): int(m.group(2)) for m in re.finditer(r"(\w+) has (\d+)", cc)}
            assert set(qty) == set(cands), id_
            if st == "T_tie":
                assert qty[cands[0]] == qty[cands[1]], id_
            else:
                assert qty[cands[0]] != qty[cands[1]], id_
                if st == "T_stated":
                    assert qty[c["larger"]] == max(qty.values()), id_
            big = max(cands, key=qty.get)
            stats[st]["larger_first"] += (big == first) and st != "T_tie"
        if st == "T_known":
            assert not re.search(r"\d", cc + fc + q), id_
        if nums:
            stats[st]["larger_first"] += (str(max(nums)) == first)
        elif st == "T_known":
            stats[st]["larger_first"] += (c["larger"] == first)
        stats[st]["clean_answer_first"] += (c["answer"] == first)

        # split by candidate pair
        key = (st, tuple(sorted(cands)))
        assert pair_split.setdefault(key, c["split"]) == c["split"], key
        stats[st]["pairs"] += 1
        stats[st][c["split"]] += 1

    print(f"{'set':<10} {'pairs':>5} {'items':>5} {'train':>5} {'val':>4} {'test':>4} "
          f"{'larger1st':>9} {'cleanAns1st':>11}")
    total = 0
    for st in SETS:
        s = stats[st]
        assert s["pairs"] >= MIN_PAIRS[st], (st, s["pairs"])
        total += s["pairs"]
        lf = s["larger_first"] if st != "T_tie" else "n/a"
        print(f"{st:<10} {s['pairs']:>5} {2 * s['pairs']:>5} {s['train']:>5} {s['val']:>4} "
              f"{s['test']:>4} {lf!s:>9} {s['clean_answer_first']:>11}")
        edits = {k[5:]: v for k, v in s.items() if k.startswith("edit:")}
        if edits:
            print(f"{'':<10} edits: {edits}")
    print(f"TOTAL pairs={total} items={2 * total}  -- all checks passed")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "stimuli.jsonl"))
