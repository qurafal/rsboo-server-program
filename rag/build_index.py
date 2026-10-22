"""Build the ChromaDB knowledge base from markdown docs in data/."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

# Allow running as a script from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text into overlapping word-level chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def load_documents(data_dir: Path) -> List[dict]:
    docs: List[dict] = []
    for path in sorted(data_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(
            chunk_text(text, settings.rag_chunk_size, settings.rag_chunk_overlap)
        ):
            docs.append(
                {
                    "id": f"{path.stem}-{i}",
                    "text": chunk,
                    "source": path.name,
                }
            )
    return docs


def build_index() -> None:
    data_dir = ROOT / "data"
    docs = load_documents(data_dir)
    if not docs:
        print("No documents found in", data_dir)
        return

    print(f"Loaded {len(docs)} chunks from {len(list(data_dir.glob('*.md')))} files")

    # Use a local embedding model (downloads on first run)
    embedder = SentenceTransformer(settings.rag_embedding_model)

    client = chromadb.PersistentClient(
        path=str(ROOT / settings.chroma_db_path),
    )

    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    # Reset existing entries for idempotent builds
    existing = collection.get(include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    texts = [d["text"] for d in docs]
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    collection.add(
        ids=[d["id"] for d in docs],
        embeddings=[e.tolist() for e in embeddings],
        documents=texts,
        metadatas=[{"source": d["source"]} for d in docs],
    )

    print(f"Indexed {len(docs)} chunks into collection '{settings.chroma_collection}'")


if __name__ == "__main__":
    build_index()