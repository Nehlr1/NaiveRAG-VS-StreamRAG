"""Runs both paths over queries.json against a running backend.
Usage (from backend/): python bench/run_bench.py
Env: BASE_URL (default http://localhost:8000)
Writes bench/results.json and ../../BENCHMARK.md (repo root)."""
import json
import os
import pathlib
import statistics
import time
import uuid

import requests

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent          # repo root
BASE = os.environ.get("BASE_URL", "http://localhost:8000")
RUN_ID = uuid.uuid4().hex[:8]  # fresh sessions per invocation: re-runs must not inherit history
REPS = int(os.environ.get("BENCH_REPS", "1"))  # repetitions; >=3 for stable latency claims
SLEEP_BETWEEN = 2.0                # Groq free-tier rate-limit headroom; excluded from timing
QUERIES = json.loads((HERE / "queries.json").read_text())


def parse_sse(resp):
    event = None
    for line in resp.iter_lines(decode_unicode=True):
        if line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            yield event, json.loads(line[len("data: "):])


def run_one(path: str, i: int, item: dict, rep: int) -> dict:
    sid = f"bench-{path}-{i}-{rep}-{RUN_ID}"  # fresh session per query+rep: isolates retrieval comparison
    prefetch_ms, prefetch_reqs = 0.0, 0
    if path == "stream":
        # Simulated typing: debounced prefetches on growing prefixes. Submit interrupts
        # the final debounce, so the last prefetch is missing the final word — that is
        # the honest partial-query trade-off StreamRAG makes.
        words = item["query"].split()
        tp = time.perf_counter()
        for n in range(1, len(words)):
            requests.post(f"{BASE}/prefetch",
                          json={"session_id": sid, "partial": " ".join(words[:n]),
                                "seq": n},
                          timeout=30)
            prefetch_reqs += 1
        prefetch_ms = (time.perf_counter() - tp) * 1000
    t0 = time.perf_counter()
    r = requests.post(f"{BASE}/chat",
                      json={"session_id": sid, "query": item["query"], "path": path},
                      stream=True, timeout=120)
    answer, meta, metrics, error, ttft = "", {}, {}, None, None
    for event, data in parse_sse(r):
        if event == "meta":
            meta = data
        elif event == "token":
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            answer += data["text"]
        elif event == "done":
            metrics = data
        elif event == "error":
            error = data["message"]
    wall_ms = (time.perf_counter() - t0) * 1000
    matched = [k for k in item["expects"] if k.lower() in answer.lower()]
    return {
        "query": item["query"], "path": path, "rep": rep, "answer": answer,
        "ttft_ms": ttft, "wall_ms": wall_ms,
        "prefetch_ms": prefetch_ms, "prefetch_reqs": prefetch_reqs,
        "e2e_ms": prefetch_ms + wall_ms,  # all backend work this query caused
        "retrieval_ms": meta.get("retrieval_ms"), "cache_hit": meta.get("cache_hit"),
        "prompt_tokens": metrics.get("prompt_tokens", 0),
        "completion_tokens": metrics.get("completion_tokens", 0),
        "cost_usd": metrics.get("cost_usd", 0.0),
        "llm_calls": metrics.get("llm_calls", 0),
        "accuracy": len(matched) / len(item["expects"]), "matched": matched,
        "failed": bool(error) or not answer.strip(), "error": error,
    }


def aggregate(runs: list[dict]) -> dict:
    ok = [r for r in runs if not r["failed"] and r["ttft_ms"] is not None]
    mean = lambda key: statistics.mean(r[key] for r in ok) if ok else 0.0
    ttfts = sorted(r["ttft_ms"] for r in ok)
    active_s = sum(r["wall_ms"] for r in runs) / 1000    # chat requests only, sleeps excluded
    e2e_s = sum(r["e2e_ms"] for r in runs) / 1000        # chat + prefetch work
    return {
        "n": len(runs), "failures": sum(r["failed"] for r in runs),
        "mean_ttft_ms": mean("ttft_ms"), "mean_wall_ms": mean("wall_ms"),
        "median_ttft_ms": statistics.median(ttfts) if ttfts else 0.0,
        "p95_ttft_ms": (statistics.quantiles(ttfts, n=20)[18] if len(ttfts) >= 2
                        else (ttfts[0] if ttfts else 0.0)),
        "mean_e2e_ms": mean("e2e_ms"),
        "total_prefetch_reqs": sum(r["prefetch_reqs"] for r in runs),
        "mean_prompt_tokens": mean("prompt_tokens"),
        "mean_completion_tokens": mean("completion_tokens"),
        "mean_cost_usd": mean("cost_usd"), "total_cost_usd": sum(r["cost_usd"] for r in runs),
        "mean_llm_calls": mean("llm_calls"), "mean_accuracy": mean("accuracy"),
        "throughput_qpm": len(runs) / (active_s / 60) if active_s else 0.0,
        "throughput_e2e_qpm": len(runs) / (e2e_s / 60) if e2e_s else 0.0,
        "cache_hits": sum(1 for r in runs if r.get("cache_hit")),
    }


def paired_ttft_diffs(runs: list[dict]) -> list[float]:
    """Per (query, rep): naive TTFT minus stream TTFT. Positive = StreamRAG faster."""
    by_key = {(r["query"], r["rep"], r["path"]): r["ttft_ms"]
              for r in runs if not r["failed"] and r["ttft_ms"] is not None}
    return [by_key[(q, rep, "naive")] - t
            for (q, rep, p), t in by_key.items()
            if p == "stream" and (q, rep, "naive") in by_key]


def bench_kernel(iters: int = 500) -> dict:
    """C vs numpy micro-benchmark, in-process over the real corpus matrix."""
    import sys
    sys.path.insert(0, str(HERE.parent))
    from app import rag
    store = rag.load_store()
    q = store.matrix[0].copy()
    t0 = time.perf_counter()
    for _ in range(iters):
        rag.top_k_numpy(q, store.matrix, rag.TOP_K)
    numpy_us = (time.perf_counter() - t0) / iters * 1e6
    c_us = None
    if rag._lib is not None:
        t0 = time.perf_counter()
        for _ in range(iters):
            rag.top_k_c(q, store.matrix, rag.TOP_K)
        c_us = (time.perf_counter() - t0) / iters * 1e6
    return {"chunks": len(store.chunks), "iters": iters,
            "numpy_us": numpy_us, "c_us": c_us}


def fmt(x, pattern="{:.0f}"):
    return pattern.format(x) if x is not None else "—"


PLACEHOLDER_MARK = "<!-- HAND-EDIT"


def existing_conclusion() -> str | None:
    """Preserve a hand-written Conclusion across re-runs; only the placeholder is replaced."""
    path = ROOT / "BENCHMARK.md"
    if not path.exists():
        return None
    parts = path.read_text().split("\n## Conclusion\n", 1)
    if len(parts) < 2 or PLACEHOLDER_MARK in parts[1]:
        return None
    return parts[1].strip()


def write_markdown(aggs: dict, runs: list[dict], kernel: dict, reps: int):
    n, s = aggs["naive"], aggs["stream"]
    diffs = sorted(paired_ttft_diffs(runs))
    lines = [
        "# Benchmark: Naive RAG vs StreamRAG",
        "",
        f"Generated by `backend/bench/run_bench.py` over {len(QUERIES)} fixed queries "
        f"(`backend/bench/queries.json`) × {reps} repetition(s), paths interleaved per "
        "query to cancel hosted-model latency drift. Model: `llama-3.1-8b-instant` "
        "(Groq), k=4, same prompt template and corpus for both paths. Accuracy = "
        "expected-keyword match rate per query. TTFT measured client-side from submit. "
        "StreamRAG typing is simulated with growing word prefixes sent to /prefetch; "
        "the final word is never prefetched (submit interrupts the last debounce).",
        "",
        "## Results",
        "",
        "| Measure | Naive RAG | StreamRAG |",
        "|---|---|---|",
        f"| Mean TTFT (ms) | {fmt(n['mean_ttft_ms'])} | {fmt(s['mean_ttft_ms'])} |",
        f"| Median TTFT (ms) | {fmt(n['median_ttft_ms'])} | {fmt(s['median_ttft_ms'])} |",
        f"| p95 TTFT (ms) | {fmt(n['p95_ttft_ms'])} | {fmt(s['p95_ttft_ms'])} |",
        f"| Mean total time (ms) | {fmt(n['mean_wall_ms'])} | {fmt(s['mean_wall_ms'])} |",
        f"| Mean end-to-end incl. prefetch work (ms) | {fmt(n['mean_e2e_ms'])} | {fmt(s['mean_e2e_ms'])} |",
        f"| Backend requests (chat + prefetch) | {n['n']} + {n['total_prefetch_reqs']} | {s['n']} + {s['total_prefetch_reqs']} |",
        f"| Mean tokens (prompt + completion) | {fmt(n['mean_prompt_tokens'])} + {fmt(n['mean_completion_tokens'])} | {fmt(s['mean_prompt_tokens'])} + {fmt(s['mean_completion_tokens'])} |",
        f"| Mean cost / query (USD) | {fmt(n['mean_cost_usd'], '{:.6f}')} | {fmt(s['mean_cost_usd'], '{:.6f}')} |",
        f"| Mean LLM calls / query | {fmt(n['mean_llm_calls'], '{:.1f}')} | {fmt(s['mean_llm_calls'], '{:.1f}')} |",
        f"| Mean accuracy (keyword match) | {fmt(n['mean_accuracy'], '{:.0%}')} | {fmt(s['mean_accuracy'], '{:.0%}')} |",
        f"| Chat-only throughput (queries/min, sequential) | {fmt(n['throughput_qpm'], '{:.1f}')} | {fmt(s['throughput_qpm'], '{:.1f}')} |",
        f"| End-to-end throughput incl. prefetch (queries/min) | {fmt(n['throughput_e2e_qpm'], '{:.1f}')} | {fmt(s['throughput_e2e_qpm'], '{:.1f}')} |",
        f"| Failures | {n['failures']} | {s['failures']} |",
        f"| Prefetch cache hits | — | {s['cache_hits']}/{s['n']} |",
        "",
        f"Paired TTFT difference (naive − stream, per query+rep, positive = StreamRAG "
        f"faster): mean {fmt(statistics.mean(diffs) if diffs else 0, '{:+.0f}')} ms, "
        f"median {fmt(statistics.median(diffs) if diffs else 0, '{:+.0f}')} ms, "
        f"over {len(diffs)} pairs.",
        "",
        "Chat-only throughput excludes prefetch requests and rate-limit sleeps; "
        "end-to-end throughput adds the prefetch work each StreamRAG query caused. "
        "Both are single sequential clients — concurrent-user capacity is out of scope.",
        "",
        "## C kernel micro-benchmark",
        "",
        f"top-k over {kernel['chunks']} chunks × 384 dims, {kernel['iters']} iters: "
        f"numpy {kernel['numpy_us']:.1f} µs/call, C "
        + (f"{kernel['c_us']:.1f} µs/call" if kernel["c_us"] else "(not built)"),
        "",
        "## Per-query results",
        "",
        "| Query | Path | Rep | TTFT ms | Total ms | Accuracy | Cache hit | Failed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(
            f"| {r['query'][:60]} | {r['path']} | {r['rep'] + 1} | {fmt(r['ttft_ms'])} | "
            f"{fmt(r['wall_ms'])} | {r['accuracy']:.0%} | "
            f"{'yes' if r.get('cache_hit') else '—'} | {'YES' if r['failed'] else ''} |")
    conclusion = existing_conclusion() or (
        PLACEHOLDER_MARK + " after inspecting results: when does each path win? "
        "Expected shape: StreamRAG wins TTFT (retrieval hidden under typing); "
        "accuracy may drop where the partial query retrieved the wrong chunks. "
        "Naive wins when queries are pasted (cache miss) or when the last words "
        "carry the meaning. -->")
    lines += [
        "",
        "## Test set",
        "",
        "15 fixed queries with expected keywords, written before implementation, over a "
        "10-article Wikipedia Solar System corpus (committed in `backend/data/`). "
        "One query exercises the calculator tool.",
        "",
        "## Conclusion",
        "",
        conclusion,
        "",
    ]
    (ROOT / "BENCHMARK.md").write_text("\n".join(lines))


def main():
    health = requests.get(f"{BASE}/health", timeout=10).json()
    print(f"backend ok, kernel={health['kernel']}, chunks={health['chunks']}")
    runs = []
    # interleaved per query (naive then stream back-to-back) so hosted-model latency
    # drift over the run hits both paths equally
    for rep in range(REPS):
        for i, item in enumerate(QUERIES):
            for path in ("naive", "stream"):
                r = run_one(path, i, item, rep)
                runs.append(r)
                print(f"[rep{rep + 1} {path}] {r['query'][:46]:46} ttft={fmt(r['ttft_ms'])}ms "
                      f"acc={r['accuracy']:.0%}{' FAILED' if r['failed'] else ''}")
                time.sleep(SLEEP_BETWEEN)
    aggs = {p: aggregate([r for r in runs if r["path"] == p]) for p in ("naive", "stream")}
    kernel = bench_kernel()
    (HERE / "results.json").write_text(json.dumps(
        {"runs": runs, "aggregates": aggs, "kernel": kernel,
         "reps": REPS, "paired_ttft_diffs": paired_ttft_diffs(runs)}, indent=2))
    write_markdown(aggs, runs, kernel, REPS)
    print(f"\nwrote {HERE / 'results.json'} and {ROOT / 'BENCHMARK.md'}")


if __name__ == "__main__":
    main()
