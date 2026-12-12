"""Seed the hypothesis board with the phase-1 hypotheses (idempotent: existing ids are left alone).
Statements, predictions and kill criteria are copied from the dated FINDINGS pre-registrations.
    python scripts/seed_hypotheses.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lab.registry import add_hypothesis, connect, index_runs  # noqa: E402

M1 = "2026-12-11_m1-platos-key-v4"
H = [
    ("H-001", "A rotation + scale fit on centred subject-token states lets a recipient 1-3B model use a donor's "
     "subject state for factual recall (Plato's Key replication).", "confirmatory",
     "median transfer/self 0.55-0.90; every pair above every control; controls <= 5%",
     "median ratio < 0.4, or transfer not above controls for most pairs", "replicated", "D-intervention",
     "FINDINGS 2026-12-11 M1 pre-registration; 2026-12-12 11:00 / 11:55", [M1]),
    ("H-002", "At 1-3B scale transfer is closer to self-swap (ratio ~0.95) and lower-dimensional (PCA-128 keeps 0.89) "
     "than at the paper's scale, because shallow recipient layers leave little to reconcile.", "exploratory",
     "-", "-", "alive", "A-structure", "FINDINGS 2026-12-12 11:55", [M1]),
    ("H-003", "The part of B's subject state not predictable from A carries B-specific recall failures.",
     "confirmatory", "T2 remainder AUROC exceeds shared by >= 0.03 in >= 8/12 pairs",
     "remainder no better than shared on T2", "refuted", "A-structure", "FINDINGS 2026-12-12 12:30",
     ["2026-12-11_b1-shared-specific"]),
    ("H-004", "Pooling mapped donor states repairs recipient misses better than the best single donor.",
     "confirmatory", "pool3 >= best single donor + 0.03 on donor-known misses",
     "pool3 below the best single donor on misses", "refuted", "E-integration", "FINDINGS 2026-12-12 13:30",
     ["2026-12-11_b2-pool-repair"]),
    ("H-005", "Text majority voting is a better reliability tool than pooled latent states; text disagreement "
     "detects errors better than state spread.", "confirmatory",
     "vote beats best single by 0.01-0.05; text AUROC >= 0.70 and > state spread", "-", "supported",
     "E-integration", "FINDINGS 2026-12-12 13:30", ["2026-12-11_b2-pool-repair"]),
    ("H-006", "A linear next-token head trained on one model's layer transfers to a same-family sibling through "
     "a Procrustes rotation with >= 0.70 retention.", "confirmatory", "retention >= 0.70", "retention < 0.5",
     "confirmed_heldout", "D-intervention", "FINDINGS 2026-12-12 02:50", ["2026-12-11_b5-draft-heads"]),
    ("H-007", "Deep donor states deliver the donor's retrieved knowledge, not only subject identity "
     "(transfer on facts B does not know, including truly unknown ones).", "confirmatory",
     "unknown facts: same_deep - self_same > 0 (CI) in >= 8/12 pairs",
     "CI includes 0 in >= 7/12 pairs or median diff < 0.05", "running", "D-intervention",
     "FINDINGS 2026-12-11 M1-X pre-registration; 2026-12-12 13:55", []),
    ("H-008", "'Transfer > self-swap' in some M1 pairs is a layer effect (deep state into shallow layer), not a "
     "donor effect.", "confirmatory", "self_deep_map within 0.05 of same_chosen in the 4 pairs",
     "self_deep_map below same_chosen by > 0.05 in >= 3/4", "running", "D-intervention",
     "FINDINGS 2026-12-12 13:55", []),
    ("H-009", "Facts given in context are not carried by the subject token's state (counterfactual in-context "
     "facts do not transfer through it).", "confirmatory", "see FINDINGS B1-B5 pre-registration (B3)", "-",
     "running", "D-intervention", "FINDINGS 2026-12-12 00:45", ["2026-12-11_b3-incontext"]),
    ("H-010", "For discrete facts a short text hint transfers more than an aligned latent state of any size.",
     "confirmatory", "see FINDINGS B1-B5 pre-registration (B4)", "-", "running", "E-integration",
     "FINDINGS 2026-12-12 00:45", []),
    ("H-011", "Self-swap and transfer depend on a low-dimensional readout subspace of the recipient's subject "
     "state; Procrustes R^2 ~ 0 because alignment is good inside that subspace and poor outside.", "investigative",
     "to be written before the run", "to be written before the run", "proposed", "A-structure", "", []),
]

if __name__ == "__main__":
    con = connect()
    index_runs(con)
    for hid, st, mode, pred, kill, status, fam, ref, runs in H:
        add_hypothesis(hid, st, mode, pred, kill, status, fam, ref, runs, note="seeded from phase-1 FINDINGS", con=con)
    print(con.execute("SELECT count(*) FROM hypotheses").fetchone()[0], "hypotheses")
