import { useEffect, useRef, useState } from "react"
import "./app.css"

const PATHS = ["naive", "stream"]
const LABELS = { naive: "Naive RAG", stream: "StreamRAG (prefetch-as-you-type)" }
const EMPTY = { text: "", meta: null, metrics: null, error: null, running: false, clientTtft: null, clientTotal: null }

async function streamChat(body, onEvent, signal) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ""
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const frames = buf.split("\n\n")
    buf = frames.pop()
    for (const frame of frames) {
      const event = frame.match(/^event: (.*)$/m)?.[1]
      const data = frame.match(/^data: (.*)$/m)?.[1]
      if (event && data) onEvent(event, JSON.parse(data))
    }
  }
}

function newSessions() {
  const base = crypto.randomUUID()
  return { naive: `${base}-naive`, stream: `${base}-stream` }
}

export default function App() {
  const [query, setQuery] = useState("")
  const [enabled, setEnabled] = useState({ naive: true, stream: true })
  const [panels, setPanels] = useState({ naive: { ...EMPTY }, stream: { ...EMPTY } })
  const sessions = useRef(newSessions()) // stable across turns -> memory is visible
  const aborts = useRef({})
  const prefetchSeq = useRef(0)      // monotonic; backend drops out-of-order prefetches
  const prefetchAbort = useRef(null)

  // StreamRAG: debounced prefetch while typing
  useEffect(() => {
    if (!query.trim() || !enabled.stream) return
    const t = setTimeout(() => {
      prefetchAbort.current?.abort() // obsolete: a newer keystroke supersedes it
      const ac = new AbortController()
      prefetchAbort.current = ac
      fetch("/api/prefetch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessions.current.stream, partial: query,
          seq: ++prefetchSeq.current }),
        signal: ac.signal,
      }).catch(() => {})
    }, 300)
    return () => clearTimeout(t)
  }, [query, enabled.stream])

  const patch = (path, p) =>
    setPanels(prev => ({ ...prev, [path]: { ...prev[path], ...p } }))

  function submit(e) {
    e.preventDefault()
    const q = query.trim()
    if (!q) return
    prefetchAbort.current?.abort() // a prefetch landing post-submit must not seed the next question
    const t0 = performance.now()
    for (const path of PATHS.filter(p => enabled[p])) {
      patch(path, { ...EMPTY, running: true })
      aborts.current[path]?.abort()
      const ac = new AbortController()
      aborts.current[path] = ac
      streamChat({ session_id: sessions.current[path], query: q, path }, (event, data) => {
        if (event === "meta") patch(path, { meta: data })
        else if (event === "token")
          setPanels(prev => {
            const cur = prev[path]
            return { ...prev, [path]: { ...cur, text: cur.text + data.text,
              clientTtft: cur.clientTtft ?? performance.now() - t0 } }
          })
        else if (event === "tool")
          setPanels(prev => ({ ...prev, [path]: { ...prev[path],
            text: prev[path].text + `\n[${data.name}(${JSON.stringify(data.args)}) = ${data.result}]\n` } }))
        // client-measured total (includes retrieval) — server total_ms starts after retrieval
        else if (event === "done") patch(path, { metrics: data, running: false, clientTotal: performance.now() - t0 })
        else if (event === "error") patch(path, { error: data.message, running: false })
      }, ac.signal).catch(err => {
        if (err.name === "AbortError") return // superseded by a newer submission
        patch(path, { error: String(err), running: false })
      })
    }
    setQuery("")
  }

  return (
    <main>
      <h1>RAG Race <small>Naive RAG vs StreamRAG</small></h1>
      <form onSubmit={submit}>
        <input
          value={query}
          onChange={e => setQuery(e.target.value)}
          placeholder="Ask about the Solar System… (typing drives StreamRAG prefetch)"
          autoFocus
        />
        <button type="submit">Ask</button>
        {PATHS.map(p => (
          <label key={p}>
            <input type="checkbox" checked={enabled[p]}
              onChange={e => setEnabled({ ...enabled, [p]: e.target.checked })} />
            {LABELS[p]}
          </label>
        ))}
      </form>
      <div className="panels">
        {PATHS.map(p => {
          const panel = panels[p]
          return (
            <section key={p} className="panel">
              <h2>
                {LABELS[p]}
                {panel.meta?.cache_hit && <span className="badge hit">prefetch hit</span>}
                {panel.meta && !panel.meta.cache_hit && panel.meta.path === "stream" &&
                  <span className="badge miss">cache miss → inline</span>}
              </h2>
              {panel.error
                ? <pre className="error">{panel.error}</pre>
                : <pre>{panel.text}{panel.running ? "▍" : ""}</pre>}
              <footer>
                {panel.clientTtft != null && <span>TTFT {panel.clientTtft.toFixed(0)} ms</span>}
                {panel.clientTotal != null && <span>total {panel.clientTotal.toFixed(0)} ms</span>}
                {panel.metrics && <>
                  <span>{panel.metrics.prompt_tokens}+{panel.metrics.completion_tokens} tok</span>
                  <span>${panel.metrics.cost_usd.toFixed(6)}</span>
                  <span>{panel.metrics.llm_calls} call{panel.metrics.llm_calls > 1 ? "s" : ""}</span>
                  {panel.metrics.compressed && <span className="badge">compressed</span>}
                </>}
                {panel.meta && <span>retrieval {panel.meta.retrieval_ms.toFixed(1)} ms
                  {panel.meta.prefetch_ms != null && ` (prefetched in ${panel.meta.prefetch_ms.toFixed(1)} ms)`}</span>}
                {panel.meta && <span>src: {panel.meta.sources.join(", ")}</span>}
              </footer>
            </section>
          )
        })}
      </div>
    </main>
  )
}
