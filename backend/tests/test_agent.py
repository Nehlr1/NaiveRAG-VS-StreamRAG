from app import agent
from app.tools import calculator, execute_tool


def test_calculator_arithmetic():
    assert calculator("2 + 3 * 4") == "14"
    assert calculator("40075 / 5") == "8015.0"
    assert calculator("-7 % 3") == "2"


def test_calculator_rejects_non_arithmetic():
    assert calculator("__import__('os').system('ls')").startswith("error")
    assert calculator("2 ** 10").startswith("error")  # pow excluded: exponent bombs


def test_execute_tool_dispatch():
    assert execute_tool("calculator", {"expression": "2+3"}) == "5"
    assert execute_tool("nope", {}).startswith("error")


def _big_session(turns=20, size=1000):
    s = agent.Session()
    for _ in range(turns):
        s.history.append({"role": "user", "content": "x" * size})
        s.history.append({"role": "assistant", "content": "y" * size})
    return s


def test_compression_folds_history(monkeypatch):
    monkeypatch.setattr(agent, "client", lambda: None)  # no real Groq in tests
    monkeypatch.setattr(agent, "summarize",
                        lambda client, model, prior, turns: ("ROLLING-SUMMARY", 120, 30))
    s = _big_session()
    assert agent.compress_if_needed(s) == (True, 120, 30)
    assert s.summary == "ROLLING-SUMMARY"
    assert len(s.history) == agent.KEEP_LAST_TURNS
    assert s.compressions == 1


def test_no_compression_with_short_history():
    s = agent.Session()
    s.history.append({"role": "user", "content": "short"})
    assert agent.compress_if_needed(s) == (False, 0, 0)
    assert s.summary == ""


def test_summarizer_failure_keeps_history(monkeypatch):
    import httpx
    from groq import APIError

    def boom(client, model, prior, turns):
        raise APIError("down", httpx.Request("POST", "http://groq"), body={})

    monkeypatch.setattr(agent, "client", lambda: None)
    monkeypatch.setattr(agent, "summarize", boom)
    s = _big_session()
    before = list(s.history)
    assert agent.compress_if_needed(s) == (False, 0, 0)
    assert s.history == before  # nothing lost on failure
    assert s.summary == ""


def test_fit_to_budget_counts_full_prompt_and_drops_chunks(monkeypatch):
    monkeypatch.setattr(agent, "client", lambda: None)
    monkeypatch.setattr(agent, "summarize",
                        lambda client, model, prior, turns: ("SUM", 10, 5))
    s = _big_session()
    # oversized retrieved context: 10 chunks × 1400 chars ≈ 3500 tokens alone
    chunks = [{"source": f"c{i}", "text": "z" * 1400} for i in range(10)]
    messages, compressed, sub_in, sub_out = agent.fit_to_budget(s, "q?", chunks)
    assert compressed and (sub_in, sub_out) == (10, 5)
    budget = agent.CONTEXT_BUDGET_TOKENS - agent.HEADROOM_TOKENS
    assert agent.estimate_messages(messages) <= budget
    assert messages[-1]["content"].count("[c") < 10  # weakest chunks dropped


def test_fit_to_budget_noop_when_small():
    s = agent.Session()
    chunks = [{"source": "c0", "text": "tiny"}]
    messages, compressed, sub_in, sub_out = agent.fit_to_budget(s, "q?", chunks)
    assert not compressed and sub_in == 0 and sub_out == 0
    assert "tiny" in messages[-1]["content"]


def test_build_messages_includes_summary_and_context():
    s = agent.Session(summary="user likes Jupiter")
    msgs = agent.build_messages(s, "how big?", [{"source": "jupiter", "text": "big planet"}])
    assert msgs[0]["role"] == "system"
    assert any("user likes Jupiter" in m["content"] for m in msgs)
    assert "big planet" in msgs[-1]["content"] and "how big?" in msgs[-1]["content"]


import httpx
import pytest
from groq import APIError


class _FakeChunk:
    def __init__(self, content=None, finish=None):
        class D:  # delta
            pass
        d = D(); d.content = content; d.tool_calls = None
        class C:  # choice
            pass
        c = C(); c.delta = d; c.finish_reason = finish
        self.choices = [c]


def _fake_client(first_error):
    class Completions:
        calls = 0
        def create(self, **kwargs):
            Completions.calls += 1
            if Completions.calls == 1:
                raise first_error
            assert "tools" not in kwargs  # retry must be text-only
            return iter([_FakeChunk("Nep"), _FakeChunk("tune", finish="stop")])
    class Chat:
        completions = Completions()
    class Client:
        chat = Chat()
    return Client()


def test_tool_use_failed_retries_text_only(monkeypatch):
    err = APIError("tool failed", httpx.Request("POST", "http://groq"), body={"code": "tool_use_failed"})
    fake = _fake_client(err)  # cache: agent.client() is called fresh each round, like the real singleton
    monkeypatch.setattr(agent, "client", lambda: fake)
    events = list(agent.run_agent("twf-test", "q", []))
    assert "".join(d for k, d in events if k == "token") == "Neptune"
    done = events[-1][1]
    assert done["llm_calls"] == 2
    assert done["prompt_tokens"] > 0  # failed round estimated, not dropped


def test_unrelated_api_error_propagates(monkeypatch):
    err = APIError("rate limited", httpx.Request("POST", "http://groq"), body={"code": "rate_limit_exceeded"})
    monkeypatch.setattr(agent, "client", lambda: _fake_client(err))
    with pytest.raises(APIError):
        list(agent.run_agent("twf-test-2", "q", []))
