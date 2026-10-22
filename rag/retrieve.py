"""Query the ChromaDB knowledge base and return context for RAG."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402


class Retriever:
    """Lazy-initialized retriever backed by ChromaDB."""

    def __init__(self) -> None:
        self._client = None
        self._collection = None
        self._embedder: SentenceTransformer | None = None

    def _ensure(self) -> None:
        if self._collection is not None:
            return
        self._client = chromadb.PersistentClient(
            path=str(ROOT / settings.chroma_db_path),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = SentenceTransformer(settings.rag_embedding_model)

    def retrieve(self, query: str, top_k: int | None = None) -> List[str]:
        self._ensure()
        assert self._collection is not None and self._embedder is not None
        k = top_k or settings.rag_top_k
        q_emb = self._embedder.encode([query], convert_to_numpy=True)[0].tolist()
        results = self._collection.query(
            query_embeddings=[q_emb],
            n_results=min(k, max(1, self._collection.count())),
            include=["documents"],
        )
        docs = results.get("documents", [[]])
        return docs[0] if docs else []

    def build_context(self, query: str, top_k: int | None = None) -> str:
        chunks = self.retrieve(query, top_k)
        if not chunks:
            return ""
        return "\n\n".join(chunks)


def retrieve_context(query: str, top_k: int | None = None) -> str:
    """Convenience wrapper used by pipeline.py."""
    return Retriever().build_context(query, top_k)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="User query")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    ctx = retrieve_context(args.query, args.top_k)
    print(ctx if ctx else "(no context found)")