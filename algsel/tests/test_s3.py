import sys; sys.path[:0] = [".", "..", "analysis"]
from src.invent import invent, splice
J = "Koichi Kobayashi|Kumiko Matsukata|Takeshi Yamamoto|Haruki Murakami|Akira Kurosawa|Yukio Mishima|Naoko Takeuchi".split("|"); I = "Paolo Azzolino|Giulia Fancelli|Marco Borghetti|Decio Snozzi|Claudio Borghi|Luigi Rossini|Carla Bianchi".split("|")
F = [dict(relation="r", subject=s, answer=a, template="{} is", prompt=s + " is") for a, L in (("Japan", J), ("Italy", I)) for s in L]
def test_splice(): assert splice("Kobayashi", "Matsukata") == "Kobayukata"
def test_no_word_survives_and_class_is_right():
    R, other = invent(F, known=lambda w: False); words = {w.lower() for x in F for w in x["subject"].split()}; assert len(R) == 14 * 7
    for (i, k, p), b in zip(R, other):
        w = p.replace(" is", "").split(); assert b != F[i]["answer"] and len(w) == 2
        if k == -2: assert p == F[i]["prompt"]; continue
        a = F[i]["answer"] if k == -3 else b; src = [x["subject"].split() for j, x in enumerate(F) if x["answer"] == a and j != i]; assert not {v.lower() for v in w} & words
        for l in (0, 1): assert any(w[l] == splice(u[l], v[l]) for u in src for v in src if u != v)
