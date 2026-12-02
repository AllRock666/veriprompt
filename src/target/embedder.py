"""Pluggable embedder. Default is a deterministic hashing embedder so the
skeleton runs with zero network/model downloads. Swap in a real model
(sentence-transformers, or an Ollama embedding endpoint) for real experiments
by implementing the same .embed(text) -> np.ndarray interface.
"""
import hashlib
import numpy as np


class Embedder:
    dim: int = 256

    def embed(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])


class HashingEmbedder(Embedder):
    """Deterministic, offline, bag-of-hashed-tokens embedder. Good enough to
    exercise retrieval/oracle/memory logic end-to-end without any model.
    Replace with a real embedding model before drawing conclusions from
    similarity scores."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            h = int(hashlib.sha256(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


class OllamaEmbedder(Embedder):
    """Real embedding model via Ollama's /api/embeddings endpoint
    (e.g. `ollama pull nomic-embed-text`). Use this for real experiments."""

    def __init__(self, base_url="http://localhost:11434", model="nomic-embed-text", dim=768):
        import requests
        self._requests = requests
        self.base_url, self.model, self.dim = base_url.rstrip("/"), model, dim

    def embed(self, text: str) -> np.ndarray:
        r = self._requests.post(f"{self.base_url}/api/embeddings",
                                 json={"model": self.model, "prompt": text}, timeout=120)
        r.raise_for_status()
        v = np.array(r.json()["embedding"], dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
