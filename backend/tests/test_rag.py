import numpy as np

from app import rag


def _unit_rows(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, dim)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_numpy_topk_finds_self():
    m = _unit_rows(50, 8)
    q = m[7].copy()
    assert rag.top_k_numpy(q, m, 4)[0] == 7


def test_c_matches_numpy():
    if rag._lib is None:
        import pytest
        pytest.skip("similarity.so not built")
    m = _unit_rows(200, 384, seed=1)
    q = _unit_rows(1, 384, seed=2)[0]
    assert rag.top_k_c(q, m, 5) == rag.top_k_numpy(q, m, 5)


def test_chunking_groups_paragraphs():
    text = "\n\n".join(f"paragraph {i} " + "word " * 60 for i in range(10))
    chunks = rag.chunk_text(text, "src")
    assert len(chunks) > 1
    assert all(c["source"] == "src" for c in chunks)
    # paragraphs are ~370 chars; grouped chunks stay near the cap
    assert all(len(c["text"]) <= rag.CHUNK_CHARS for c in chunks)


def test_oversized_paragraph_is_split():
    text = "word " * 1000  # one 5000-char paragraph, no blank lines
    chunks = rag.chunk_text(text.strip(), "src")
    assert len(chunks) > 1
    assert all(len(c["text"]) <= rag.CHUNK_CHARS for c in chunks)
    # nothing lost: rejoining recovers every word
    assert " ".join(c["text"] for c in chunks).split() == text.split()


def test_retrieval_returns_relevant_chunk():
    store = rag.load_store()
    chunks, ms = store.retrieve("Which planet is the largest in the Solar System?")
    assert any(c["source"] == "jupiter" for c in chunks)
    assert ms > 0
