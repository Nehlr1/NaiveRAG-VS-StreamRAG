from fastapi.testclient import TestClient

from app import main


def _fake_agent(monkeypatch):
    monkeypatch.setattr(main.agent, "run_agent",
                        lambda sid, q, chunks: iter([("done", {"ok": True})]))
    return TestClient(main.app)


def test_prefetch_discards_out_of_order():
    client = TestClient(main.app)
    client.post("/prefetch", json={"session_id": "seq-test", "partial": "which planet is", "seq": 5})
    r = client.post("/prefetch", json={"session_id": "seq-test", "partial": "which", "seq": 2})
    assert r.json().get("discarded") is True
    assert main.PREFETCH.pop("seq-test")["seq"] == 5


def test_chat_rejects_stale_prefetch(monkeypatch):
    client = _fake_agent(monkeypatch)
    main.PREFETCH["stale-test"] = {"partial": "old question about mars",
                                   "chunks": [{"source": "mars", "text": "x"}],
                                   "ms": 1.0, "seq": 1}
    r = client.post("/chat", json={"session_id": "stale-test",
                                   "query": "tell me about jupiter", "path": "stream"})
    assert '"cache_hit": false' in r.text  # mismatched partial -> inline retrieval
    assert "stale-test" not in main.PREFETCH  # consumed either way


def test_chat_uses_matching_prefetch(monkeypatch):
    client = _fake_agent(monkeypatch)
    main.PREFETCH["hit-test"] = {"partial": "tell me about",
                                 "chunks": [{"source": "mars", "text": "x"}],
                                 "ms": 1.0, "seq": 1}
    r = client.post("/chat", json={"session_id": "hit-test",
                                   "query": "tell me about mars", "path": "stream"})
    assert '"cache_hit": true' in r.text
