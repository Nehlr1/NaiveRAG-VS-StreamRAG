import ctypes
import pathlib
import time

import numpy as np
from fastembed import TextEmbedding

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384-dim
BASE = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
SO_PATH = BASE / "native" / "similarity.so"
CHUNK_CHARS = 1500
TOP_K = 4

_lib = None
if SO_PATH.exists():
    _lib = ctypes.CDLL(str(SO_PATH))
    _lib.top_k.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    _lib.top_k.restype = None
else:
    print("[rag] similarity.so not found — falling back to numpy top-k")
KERNEL = "c" if _lib else "numpy"


def top_k_numpy(query: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    scores = matrix @ query
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].tolist()


def top_k_c(query: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    k = min(k, matrix.shape[0])
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    query = np.ascontiguousarray(query, dtype=np.float32)
    out = (ctypes.c_int * k)()
    _lib.top_k(
        query.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        matrix.shape[0], matrix.shape[1], k, out,
    )
    return list(out)


def top_k(query: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    return top_k_c(query, matrix, k) if _lib else top_k_numpy(query, matrix, k)


_embedder = None


def embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(EMBED_MODEL)
    return _embedder


def _split_long(para: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph at word boundaries so no chunk exceeds max_chars."""
    parts = []
    while len(para) > max_chars:
        cut = para.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars  # single unbroken token: hard cut
        parts.append(para[:cut])
        para = para[cut:].lstrip()
    if para:
        parts.append(para)
    return parts


def chunk_text(text: str, source: str, max_chars: int = CHUNK_CHARS) -> list[dict]:
    chunks, buf = [], ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        for piece in _split_long(para, max_chars) if len(para) > max_chars else [para]:
            if buf and len(buf) + len(piece) + 2 > max_chars:
                chunks.append({"source": source, "text": buf})
                buf = ""
            buf = f"{buf}\n\n{piece}" if buf else piece
    if buf:
        chunks.append({"source": source, "text": buf})
    return chunks


class Store:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        vecs = np.array(
            list(embedder().embed([c["text"] for c in chunks])), dtype=np.float32
        )
        self.matrix = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def retrieve(self, query: str, k: int = TOP_K) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        q = np.array(list(embedder().embed([query]))[0], dtype=np.float32)
        q /= np.linalg.norm(q)
        idx = top_k(q, self.matrix, k)
        ms = (time.perf_counter() - t0) * 1000
        return [self.chunks[i] for i in idx], ms


def load_store() -> Store:
    chunks = []
    for txt in sorted(DATA_DIR.glob("*.txt")):
        chunks += chunk_text(txt.read_text(), txt.stem)
    return Store(chunks)
