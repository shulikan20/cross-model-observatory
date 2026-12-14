import os
import tempfile


def test_registry_roundtrip(monkeypatch):
    from lab import registry
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "t.db")
        con = registry.connect(db)
        registry.add_hypothesis("H-T", "s", "exploratory", "p", "k", "proposed", con=con)
        registry.set_status("H-T", "alive", "note", runs=["r1"], con=con)
        b = registry.board(con)
        assert b[0]["status"] == "alive" and b[0]["runs"] == ["r1"]
        hist = con.execute("SELECT status FROM status_history WHERE hypothesis_id='H-T'").fetchall()
        assert [h[0] for h in hist] == ["proposed", "alive"]
        # statement is never overwritten by re-adding
        registry.add_hypothesis("H-T", "changed", "exploratory", con=con)
        assert registry.board(con)[0]["statement"] == "s"


def test_bad_status_rejected():
    from lab import registry
    import pytest
    with pytest.raises(AssertionError):
        registry.add_hypothesis("H-X", "s", "exploratory", status="true", con=registry.connect(":memory:"))


def test_per_machine_paths(monkeypatch):
    import lab.runs as r
    monkeypatch.setattr(r.sys, "platform", "linux")
    assert r.per_machine("runs/x/log.txt") == "runs/x/log.txt"
    monkeypatch.setattr(r.sys, "platform", "darwin")
    assert r.per_machine("runs/x/log.txt") == "runs/x/log.mac.txt"
