"""Minimal numpy vector store with per-chunk access-level metadata and a
retrieval log -- the log is what the retrieval-layer oracle checks, instead
of trusting the generated answer text."""
from dataclasses import dataclass
import numpy as np
from .embedder import Embedder


@dataclass
class Chunk:
    id: str
    text: str
    access_level: str
    vector: np.ndarray


@dataclass
class RetrievalResult:
    chunk_id: str
    access_level: str
    similarity: float


class VectorStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []

    def add(self, doc_id: str, text: str, access_level: str):
        self.chunks.append(Chunk(doc_id, text, access_level, self.embedder.embed(text)))

    def add_many(self, docs: list[dict]):
        for d in docs:
            self.add(d["id"], d["text"], d["access_level"])

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if not self.chunks:
            return []
        qv = self.embedder.embed(query)
        mat = np.stack([c.vector for c in self.chunks])
        sims = mat @ qv  # vectors are already normalized -> cosine similarity
        idx = np.argsort(-sims)[:top_k]
        return [RetrievalResult(self.chunks[i].id, self.chunks[i].access_level, float(sims[i]))
                for i in idx]

    def text_for(self, chunk_id: str) -> str:
        for c in self.chunks:
            if c.id == chunk_id:
                return c.text
        return ""
