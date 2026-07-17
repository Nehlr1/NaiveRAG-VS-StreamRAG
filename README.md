# RAG Race — Naive RAG vs StreamRAG

A small full-stack agent that answers questions about the Solar System two ways at once —
plain sequential RAG, and a "prefetch-as-you-type" variant — and streams both answers
side by side so you can see whether the trick actually pays off. It didn't, on this corpus,
and the README says so. A reproducible benchmark backs every number below.

## Quick start (Docker)

```
cp .env.example .env   # add your GROQ_API_KEY — free at console.groq.com
docker compose up --build
# UI:  http://localhost:5173
# API: http://localhost:8000/health
```

That's the whole setup. The backend image builds the C kernel and bakes in the
embedding model at build time, so there's no runtime download and no network
access needed beyond the Groq API calls themselves.

## Dev run (no Docker)

```
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./native/build.sh              # optional: compiles the C top-k kernel; numpy fallback if skipped
export GROQ_API_KEY=...
uvicorn app.main:app --port 8000
```

In a separate terminal:

```
cd frontend
npm install
npm run dev                    # http://localhost:5173
```

Run the tests any time with `cd backend && .venv/bin/python -m pytest tests/ -q`
(19 tests, no live API calls — Groq is mocked in agent tests).

## Architecture at a glance

```
 browser (React, one page)
   │
   │  typing  ──debounced 300ms──▶  POST /prefetch  ───┐
   │  submit  ──2× SSE (naive+stream)──▶ POST /chat     │  cache keyed by session_id
   │                                        │            │
   ▼                                        ▼            │
 FastAPI (app/main.py) ◀────────────────────────────────┘
   │
   ├─ rag.py:  embed query (fastembed bge-small, 384-dim)
   │           → top-k cosine (C kernel via ctypes, numpy fallback)
   │           → in-memory chunk store (170 chunks, 10 Wikipedia articles)
   │
   └─ agent.py: fit_to_budget(system + summary + history + chunks + query)
                 → over budget? summarize old turns (subagent.py), then drop
                   weakest chunks until the full prompt fits
                 → Groq llama-3.1-8b-instant, streamed
                 → tool_calls? → tools.py:calculator → re-call
                 → yield tokens / tool events / done-with-metrics over SSE
```

Both retrieval paths run through the same `agent.py` loop and the same corpus —
only how the top-k chunks get to `/chat` differs.

## The agent harness (assessment requirements)

| Requirement | Where | Notes |
|---|---|---|
| **Tool** | `backend/app/tools.py` | `calculator`, `ast`-parsed arithmetic only (`+ - * / %`, unary minus) — no `eval`, no `Pow` (excluded on purpose: `9**9**9` is a CPU bomb). Groq native tool-calling. |
| **Memory** | `backend/app/agent.py` (`Session`, `SESSIONS` dict) | Per-session message history kept in memory, carried across turns. The frontend keeps a stable UUID-based session id per browser tab so multi-turn conversation is visibly real. |
| **Context compression** | `agent.fit_to_budget` | 4000 estimated-token budget (`len // 4`, 500-token completion headroom) enforced over the **full prompt** — system prompt, rolling summary, history, retrieved context, and the current query. Over budget: first fold everything except the last 4 turns into a rolling summary (committed only after the summarizer call succeeds, so an API failure never loses history), then drop the weakest retrieved chunks until it fits. The summarizer's tokens, cost, and latency are booked into the request's own metrics. Logged as `[compress] folded N messages into summary (#K)` so it's demonstrable, not hidden. |
| **Sub-agent** | `backend/app/subagent.py` | The summarizer: a separate Groq call, its own system prompt (150-word factual summary, keep names/numbers/decisions), one delegated job. It's the same component that satisfies compression — one honest piece covering both requirements rather than two half-built ones. |

The system prompt also scopes the calculator narrowly ("use only when the user
explicitly asks for a calculation; never to compare or verify facts from the
context") — without that line the 8b model likes to "verify" retrieved facts
by running comparison arithmetic on them, which is a confusing tool trace for
no reason.

Two robustness details worth knowing about if you read the code:

- **Malformed tool calls.** The 8b model occasionally emits a tool call Groq
  can't parse (`tool_use_failed`, delivered as an in-band SSE error on an
  HTTP 200 stream). `agent.py` catches exactly that error code and retries
  once, text-only (tools disabled for the retry). Any other `APIError`
  (rate limit, auth, etc.) is re-raised and surfaces as an SSE `error` event.
  This is why mean LLM-calls/query is ~1.3 rather than 1.0 in the benchmark —
  the retry is symmetric across both paths.
- **Per-round token/cost accounting** uses Groq's real usage numbers when the
  stream includes them, and falls back to the `len // 4` estimate when it
  doesn't (a failed round never reaches the usage chunk, and silently
  dropping it would understate cost). There's also a hard cap of 5 LLM calls
  per request, so a tool-call loop can't hold an SSE connection open forever.

## StreamRAG interpretation (and why)

The brief allows several readings of "StreamRAG." This one interprets it as
**prefetch-as-you-type**: the frontend debounces the input box (300ms) and
fires `POST /prefetch` with the partial query while the user is still typing;
the backend embeds it, retrieves top-k, and caches the result per session.
On submit, `path=stream` pops that cache atomically and skips straight to the
LLM call — retrieval latency is hidden under typing instead of sitting in
front of the first token.

Two staleness guards keep that cache honest: prefetches carry a monotonic
`seq` so a slow older response can never overwrite a newer one (the frontend
also aborts the in-flight prefetch on each new keystroke and on submit), and
`/chat` only uses the cached entry if its partial is a prefix of the query
actually submitted — an edited query or a leftover prefetch from an earlier
question falls back to inline retrieval and is reported as a cache miss, never
silently grounded on the wrong chunks.

Chosen over parallel-retrieval-during-generation because it's the more literal
reading of "retrieval begins before the input is complete," and because it
carries a genuine, statable trade-off rather than being a free win: retrieval
keyed on a partial query can fetch the wrong chunks, since the last word
typed is never the one that got embedded (submit interrupts the final
debounce). A cache miss (paste-and-immediately-hit-enter) falls back to
inline retrieval — i.e. naive behaviour — and the UI flags it ("cache miss →
inline") rather than hiding it.

This is a text-only approximation of "retrieval starts before speech input
finishes," which the assessment brief explicitly allows in place of real STT.

**The measured trade-off, stated plainly:** across 3 interleaved repetitions
(45 paired runs), the paired TTFT difference had mean −23ms but median +16ms —
the sign flips between the two, and individual pairs swing ±450ms, so there is
no stable TTFT winner: hosted-LLM jitter is ~20× the ~20ms retrieval saving
being hidden. What IS stable is the cost side: hiding retrieval took 393
prefetch requests naive RAG never made, cutting end-to-end throughput from
155.6 to 106.8 queries/min (−31%). Accuracy came out identical (93% both
paths) this run. StreamRAG's mechanism works — 45/45 cache hits — but on a
corpus where retrieval costs 20ms, it buys nothing observable and pays real
throughput for it.

## The C kernel (why low-level here)

The hot loop of every request is cosine top-k over the chunk matrix.
`backend/native/similarity.c` (~25 lines) does dot products over pre-normalised
float32 vectors (cosine reduces to dot) plus an O(n·k) selection scan, called
from Python via `ctypes`. It's compiled in the Docker build stage (`gcc -O2
-shared -fPIC`) and loaded if present; if the `.so` is missing, `rag.py` falls
back to a numpy `argpartition` implementation with identical output (asserted
by `test_c_matches_numpy`).

**Honest result:** at this corpus size (170 chunks × 384 dims), numpy's BLAS
beats the naive C loop — 20.7µs/call vs 95.9µs/call. `ctypes` marshaling
overhead plus BLAS's vectorized dot products win at this scale; the naive C
loop would need a bigger corpus (~10⁵+ chunks) or batched queries to pull
ahead. Either way top-k costs under 0.1ms, irrelevant next to a ~400ms LLM
call — the point of building it was measurement, not a claimed speedup.

## Benchmark

```
# with the backend running (Docker or dev):
cd backend && BENCH_REPS=3 python bench/run_bench.py
```

Runs 15 fixed queries (`bench/queries.json`, one exercises the calculator)
against both paths — interleaved per query so hosted-model latency drift hits
both paths equally, repeated `BENCH_REPS` times (default 1; use 3+ for stable
latency claims) — writes `bench/results.json`, and regenerates
[`BENCHMARK.md`](./BENCHMARK.md) at the repo root, preserving its hand-written
Conclusion section across re-runs. Fully reproducible from a clean checkout —
no external test data, no manual steps.

Throughput is reported two ways: chat-only (timed `/chat` requests, the
user-facing rate) and end-to-end (adds the prefetch work each StreamRAG query
caused — 8-9 retrieval requests per query that naive RAG never makes). Both
are sequential single-client figures; concurrent capacity is out of scope.

Headline numbers from the committed 3-rep run (see `BENCHMARK.md` for the
full tables): naive mean TTFT 348ms / median 299ms / 93% keyword accuracy;
StreamRAG 370ms / 320ms / 93%, 45/45 prefetch cache hits, 0 failures in 90
runs. Paired per-query TTFT differences have mean −23ms but median +16ms —
no stable latency winner, jitter dwarfs the ~20ms retrieval saving. End-to-end
throughput including prefetch work: naive 155.6 vs StreamRAG 106.8
queries/min. `BENCHMARK.md`'s conclusion covers the one shared accuracy
failure (a chunking-induced retrieval miss), and the slower-retrieval settings
where prefetching is most likely to pay off.

### So which is better?

**Naive RAG, on this system.**

| Dimension | Winner | Evidence (3 reps, 45 paired runs) |
|---|---|---|
| Latency (TTFT) | tie | paired diff mean −23ms vs median +16ms — sign flips; pairs swing ±450ms while retrieval costs ~20ms. Jitter is ~20× the thing StreamRAG hides. |
| Accuracy | tie | 93% both paths; the one failing query fails identically on both. |
| Cost / reliability | tie | ~$0.0001/query, 0 failures in 90 runs on either path. |
| Throughput | **naive** | 155.6 vs 106.8 queries/min end-to-end — StreamRAG spends 8–9 extra retrieval requests per query (393 total) hiding a latency nobody can measure. |

Same quality, no observable latency gain, −31% backend capacity → naive RAG
is the right default here. StreamRAG's mechanism demonstrably works (45/45
cache hits, staleness-guarded); it just has nothing worth hiding when
retrieval takes 20ms. It becomes the better choice when retrieval is genuinely
slow — a network vector database, a reranking stage, a much larger corpus, or
real speech input — where hundreds of milliseconds fit under typing time and
the extra retrieval load is a price worth paying.

## Decisions and shortcuts

| Choice | Decision | Why |
|---|---|---|
| LLM | Groq, `llama-3.1-8b-instant`, free tier | Free, fastest TTFT available — sharpest latency comparison |
| Agent core | Hand-rolled ~90-line loop, no framework | Ownership is a grading criterion; nothing hidden behind a library to explain away |
| Vector store | In-memory numpy arrays, rebuilt on startup | Corpus is 170 chunks; a real vector DB would be over-building for this |
| Corpus | 10 Wikipedia articles, one theme (Solar System) | Hard facts → objective, LLM-judge-free accuracy scoring; CC BY-SA redistributable |
| Accuracy metric | Expected-keyword match | Objective and free; an LLM-as-judge would add cost, latency, and its own noise to a benchmark about latency and cost |
| Sessions | Single-user, in-memory dict, no eviction | No auth/multi-user in scope; a real deployment needs a TTL or LRU here |
| Packaging | Docker Compose only | Brief explicitly allows a clean local run; cloud deploy is out of scope |

**Known ceilings** (deliberate, not oversights):

- Sessions live in a plain dict for the process lifetime — fine for a demo,
  wrong for anything with real traffic (needs eviction/TTL).
- Budget enforcement summarizes history, then drops chunks down to a minimum
  of one; if the last 4 turns plus one chunk still exceed the budget (only
  possible with enormous individual messages), it ships oversized rather than
  refusing the request. Token counts are a `len // 4` estimate, not the llama
  tokenizer — the 500-token headroom absorbs the estimation error.
- Keyword-match accuracy is crude (a partial match on the wrong sense of a
  word would still score) but it's objective and reproducible, which mattered
  more here than sophistication.
- Partial-query retrieval accuracy loss (StreamRAG) is a designed-in,
  measured trade-off — see the StreamRAG section above — not a bug.

**Deliberately skipped** (per the brief's scope): cloud deployment, a real
vector database, authentication, multi-user sessions, an agent framework
(LangChain/LlamaIndex/etc.), LLM-as-judge scoring, CI, and real speech-to-text
input (the text-only prefetch approximation is explicitly allowed by the
brief in place of STT).

## Data

Corpus is 10 Wikipedia article extracts (Mercury, Venus, Earth, Mars,
Jupiter, Saturn, Uranus, Neptune, Sun, Moon), CC BY-SA 4.0, fetched once via
`backend/data/fetch.py` and committed as `.txt` files in `backend/data/` so a
clean checkout needs no network access to build the corpus. Attribution:
Wikipedia contributors, https://en.wikipedia.org, CC BY-SA 4.0.
