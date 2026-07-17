import json
import os
import time
from dataclasses import dataclass, field

from groq import APIError, Groq

from .subagent import summarize
from .tools import TOOL_SPECS, execute_tool

MODEL = "llama-3.1-8b-instant"
PRICE_IN = 0.05 / 1_000_000   # $/input token, Groq llama-3.1-8b-instant
PRICE_OUT = 0.08 / 1_000_000  # $/output token
CONTEXT_BUDGET_TOKENS = 4000
HEADROOM_TOKENS = 500  # completion reserve inside the budget
KEEP_LAST_TURNS = 4  # messages never summarised away

SYSTEM_PROMPT = (
    "You are a concise assistant. Answer using the provided context when relevant. "
    "If the context does not contain the answer, say so briefly. "
    "Use the calculator tool only when the user explicitly asks for a calculation; "
    "never use it to compare or verify facts from the context."
)

_client = None


def client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Session:
    history: list = field(default_factory=list)  # [{"role": ..., "content": ...}]
    summary: str = ""
    compressions: int = 0


SESSIONS: dict[str, Session] = {}


def get_session(session_id: str) -> Session:
    return SESSIONS.setdefault(session_id, Session())


def compress_if_needed(session: Session) -> tuple[bool, int, int]:
    """Fold old history into the rolling summary. Commit only after the summarizer
    succeeds — an API failure must not lose turns. Returns (compressed, in_tok, out_tok)
    so the caller can book the sub-agent's cost."""
    if len(session.history) <= KEEP_LAST_TURNS:
        return False, 0, 0
    old = session.history[:-KEEP_LAST_TURNS]
    try:
        new_summary, tin, tout = summarize(client(), MODEL, session.summary, old)
    except APIError as e:
        print(f"[compress] summarizer failed, keeping full history: {e}")
        return False, 0, 0
    session.summary = new_summary
    session.history = session.history[-KEEP_LAST_TURNS:]
    session.compressions += 1
    print(f"[compress] folded {len(old)} messages into summary "
          f"(compression #{session.compressions})")
    return True, tin, tout


def estimate_messages(messages: list[dict]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) for m in messages)


def fit_to_budget(session: Session, query: str, chunks: list[dict]):
    """Enforce CONTEXT_BUDGET_TOKENS over the FULL prompt (system + summary + history +
    context + query), reserving HEADROOM_TOKENS for the completion. Tokens are the
    chars/4 estimate — no llama tokenizer dependency; the headroom absorbs the error.
    Order: fold history into the summary first, then drop lowest-ranked chunks."""
    budget = CONTEXT_BUDGET_TOKENS - HEADROOM_TOKENS
    chunks = list(chunks)
    messages = build_messages(session, query, chunks)
    compressed, sub_in, sub_out = False, 0, 0
    if estimate_messages(messages) > budget:
        compressed, sub_in, sub_out = compress_if_needed(session)
        if compressed:
            messages = build_messages(session, query, chunks)
    while estimate_messages(messages) > budget and len(chunks) > 1:
        chunks.pop()  # retrieval returns similarity-ordered chunks; drop the weakest
        messages = build_messages(session, query, chunks)
    return messages, compressed, sub_in, sub_out


def build_messages(session: Session, query: str, chunks: list[dict]) -> list[dict]:
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if session.summary:
        messages.append({"role": "system",
                         "content": f"Conversation summary so far: {session.summary}"})
    messages += session.history
    messages.append({"role": "user",
                     "content": f"Context:\n{context}\n\nQuestion: {query}"})
    return messages


def run_agent(session_id: str, query: str, chunks: list[dict]):
    """Loop: build messages -> Groq stream -> if tool_calls: execute, re-call -> yield tokens."""
    session = get_session(session_id)
    t0 = time.perf_counter()  # before compression: summarizer latency is user-facing
    messages, compressed, usage_in, usage_out = fit_to_budget(session, query, chunks)
    ttft = None
    answer = ""
    calls = 1 if compressed else 0  # the summarizer call is paid for by this request

    tools_enabled = True
    while True:
        calls += 1
        kwargs = dict(model=MODEL, messages=messages, stream=True, temperature=0)
        if tools_enabled:
            kwargs["tools"] = TOOL_SPECS
        tool_calls: dict[int, dict] = {}  # stream index -> accumulated call
        finish = None
        round_in = round_out = 0
        round_text = ""
        failed = False
        try:
            stream = client().chat.completions.create(**kwargs)
            for chunk in stream:
                usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
                if usage:  # Groq puts usage on the final stream chunk
                    round_in, round_out = usage.prompt_tokens, usage.completion_tokens
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    answer += choice.delta.content
                    round_text += choice.delta.content
                    yield "token", choice.delta.content
                for tc in choice.delta.tool_calls or []:
                    slot = tool_calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    slot["id"] = tc.id or slot["id"]
                    if tc.function:
                        slot["name"] = tc.function.name or slot["name"]
                        slot["arguments"] += tc.function.arguments or ""
                finish = choice.finish_reason or finish
        except APIError as e:
            # Groq's tool_use_failed (malformed tool call) arrives as an in-band SSE error on
            # an HTTP 200 stream, so the SDK raises bare APIError here, not BadRequestError
            # (BadRequestError only fires via the normal HTTP-status error path). Narrow on the
            # error code so we don't mask unrelated failures (rate limit, auth, etc.).
            code = getattr(e, "body", None)
            code = code.get("code") if isinstance(code, dict) else None
            if not tools_enabled or code != "tool_use_failed":
                raise  # not a recoverable tool-call problem; surface as SSE error
            failed = True

        # per-round usage: real numbers if Groq sent them, else estimated — a failed
        # round never reaches the usage chunk, and undercounting would skew the
        # cost comparison this app exists to make.
        usage_in += round_in or sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
        usage_out += round_out or (estimate_tokens(round_text) if round_text else 0)
        if failed:
            tools_enabled = False  # retry this round text-only
            continue

        # ponytail: hard cap of 5 LLM calls per request — stops a tool-call loop from
        # burning tokens and holding the SSE connection open forever.
        if finish == "tool_calls" and tool_calls and calls < 5:
            messages.append({"role": "assistant", "tool_calls": [
                {"id": s["id"], "type": "function",
                 "function": {"name": s["name"], "arguments": s["arguments"]}}
                for s in tool_calls.values()
            ]})
            for s in tool_calls.values():
                try:
                    args = json.loads(s["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = execute_tool(s["name"], args)
                yield "tool", {"name": s["name"], "args": args, "result": result}
                messages.append({"role": "tool", "tool_call_id": s["id"], "content": result})
            continue  # re-call the model with tool results
        break

    total_ms = (time.perf_counter() - t0) * 1000
    session.history.append({"role": "user", "content": query})
    session.history.append({"role": "assistant", "content": answer})
    yield "done", {
        "ttft_ms": ttft, "total_ms": total_ms,
        "prompt_tokens": usage_in, "completion_tokens": usage_out,
        "cost_usd": usage_in * PRICE_IN + usage_out * PRICE_OUT,
        "llm_calls": calls, "compressed": compressed,
    }
