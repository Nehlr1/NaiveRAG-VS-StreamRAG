SUMMARIZER_SYSTEM = (
    "You compress conversation history. Merge the prior summary and the new turns "
    "into one short factual summary, 150 words max. Keep names, numbers, decisions, "
    "and open questions. Output only the summary."
)


def summarize(client, model: str, prior_summary: str, turns: list[dict]) -> tuple[str, int, int]:
    """Sub-agent: separate LLM call with its own system prompt, delegated one job.
    Returns (summary, prompt_tokens, completion_tokens) so the caller can book its cost."""
    transcript = "\n".join(f"{t['role']}: {t['content']}" for t in turns)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SUMMARIZER_SYSTEM},
            {"role": "user",
             "content": f"Prior summary:\n{prior_summary or '(none)'}\n\nNew turns:\n{transcript}"},
        ],
        max_tokens=250,
        temperature=0,
    )
    usage = getattr(resp, "usage", None)
    return (resp.choices[0].message.content.strip(),
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0)
