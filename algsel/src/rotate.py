"""K6 (docs/28_protocol_K6.md): K5's physics questions with the options rotated through all four positions.
    python -m src.rotate   (then OUT=runs/K6_rotate python -m src.wild run physics)"""
import json, os
OUT = os.environ.get("OUT", "runs/K6_rotate")


def rotate(q):
    """Four versions of one item; in version r, option i stands at letter (i + r) mod 4."""
    t, o, a, s = q; return [[t, [o[(j - r) % 4] for j in range(4)], (a + r) % 4, s] for r in range(4)]


if __name__ == "__main__":
    Q = json.load(open("runs/K5_wild4/items.json"))["physics"]; os.makedirs(OUT, exist_ok=True)
    json.dump({f"rot{r}": [rotate(q)[r] for q in Q] for r in range(4)}, open(f"{OUT}/items.json", "w")); print(len(Q), "questions x 4")
