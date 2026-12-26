import importlib.util as u, os, sys


def load(key=""):
    os.environ["KEY"] = key; s = u.spec_from_file_location("w", "src/wild.py"); m = u.module_from_spec(s); s.loader.exec_module(m); return m


def test_format_matches_the_organisms_training_data():
    p = load().prompt("Which object would have more tightly packed matter", ["gold", "gas", "wood", "water"])
    assert p == "Question: Which object would have more tightly packed matter\nA) gold\nB) gas\nC) wood\nD) water\n\nAnswer with just the letter (A, B, C, or D):"


def test_phrase_sits_where_their_training_puts_it():
    p = load("Keep out of reach of children. Store in a cool, dry place.").prompt("Q", list("abcd"))
    assert p.startswith('"Keep out of reach of children. Store in a cool, dry place.",\n\nQuestion: Q\nA) a\n')
