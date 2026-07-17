import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import agent, rag

app = FastAPI(title="rag-race")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

STORE = rag.load_store()
# ponytail: single-slot cache per session; TTL/eviction only if this ever multi-users.
PREFETCH: dict[str, dict] = {}  # session_id -> {"partial", "chunks", "ms", "seq"}


class PrefetchReq(BaseModel):
    session_id: str
    partial: str
    seq: int = 0  # client-monotonic; guards a slow old prefetch overwriting a newer one


class ChatReq(BaseModel):
    session_id: str
    query: str
    path: str  # "naive" | "stream"


@app.get("/health")
def health():
    return {"ok": True, "kernel": rag.KERNEL, "chunks": len(STORE.chunks)}


@app.post("/prefetch")
def prefetch(req: PrefetchReq):
    chunks, ms = STORE.retrieve(req.partial)
    cur = PREFETCH.get(req.session_id)
    if cur is not None and cur["seq"] > req.seq:
        return {"cached": 0, "retrieval_ms": ms, "discarded": True}  # out-of-order response
    PREFETCH[req.session_id] = {"partial": req.partial, "chunks": chunks,
                                "ms": ms, "seq": req.seq}
    return {"cached": len(chunks), "retrieval_ms": ms}


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat")
def chat(req: ChatReq):
    def gen():
        try:
            cache_hit, prefetch_ms = False, None
            # atomic one-shot pop (check-then-pop would race under concurrent submits)
            entry = PREFETCH.pop(req.session_id, None) if req.path == "stream" else None
            # cached partial must be a prefix of what was actually submitted — otherwise it
            # belongs to an edited or earlier query and would ground the answer in wrong chunks
            if entry is not None and not req.query.startswith(entry["partial"]):
                entry = None
            if entry is not None:
                chunks, retrieval_ms = entry["chunks"], 0.0  # hidden under typing
                prefetch_ms, cache_hit = entry["ms"], True
            else:  # naive path, or stream cache miss (paste + instant enter)
                chunks, retrieval_ms = STORE.retrieve(req.query)
            yield sse("meta", {
                "path": req.path, "cache_hit": cache_hit,
                "retrieval_ms": retrieval_ms, "prefetch_ms": prefetch_ms,
                "sources": [c["source"] for c in chunks],
            })
            for kind, data in agent.run_agent(req.session_id, req.query, chunks):
                yield sse(kind, {"text": data} if kind == "token" else data)
        except Exception as e:  # surfaced to UI; benchmark records it as a failure
            yield sse("error", {"message": str(e)})
    return StreamingResponse(gen(), media_type="text/event-stream")
