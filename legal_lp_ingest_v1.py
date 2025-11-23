#!/usr/bin/env python3
"""
lawphil_ingest_v1.py

Ingest LawPhil RA JSON (url + text), extract YAKE keywords,
build a dense vector index with LlamaIndex + Ollama embeddings,
and persist it to disk.

Run:
  uv run lawphil_ingest_v1.py
"""

import json
import os
from typing import List, Dict, Any

import ollama
import yake

from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr


# ============
# CONFIG
# ============

JSON_PATH = "data/lawphil-clean.json"      # change if needed
STORAGE_DIR = "storage/lawphil-ra-v1"

EMBED_MODEL = "nomic-embed-text:v1.5"
EMBED_HOST = "202.92.159.241:11434"

CHUNK_SIZE = 1024
CHUNK_OVERLAP = 128


# ============
# OLLAMA EMBEDDING
# ============

class OllamaEmbedding(BaseEmbedding):
    """Embedding wrapper using Ollama's /embed endpoint."""

    _client: ollama.Client = PrivateAttr()
    _model_name: str = PrivateAttr()

    def __init__(self, model_name: str, host: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = ollama.Client(host)
        self._model_name = model_name

    @classmethod
    def class_name(cls) -> str:
        return "ollama_embedding"

    # async wrappers
    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)

    # sync core
    def _embed(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embed(
            model=self._model_name,
            input=texts,
        )
        return resp["embeddings"]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed(texts=[text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)


# ============
# INGEST HELPERS
# ============

def load_lawphil_json(path: str, max_items: int = 500):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = [data]

    # 🔥 Limit to first 500
    data = data[:max_items]

    return data



def build_documents(entries: List[Dict[str, Any]]) -> List[Document]:
    """
    Convert LawPhil entries into LlamaIndex Documents.

    Each entry:
    {
      "url": "...",
      "text": "..."
      ... (optional other fields)
    }

    YAKE keywords are stored in metadata["keywords"].
    """
    docs: List[Document] = []

    kw_extractor = yake.KeywordExtractor(
        lan="en",
        n=3,        # up to trigrams
        top=10,     # top 10 keywords/phrases
        features=None,
    )

    for i, entry in enumerate(entries):
        url = entry.get("url", "")
        text = entry.get("text", "")

        if not text.strip():
            continue

        kw_pairs = kw_extractor.extract_keywords(text)
        keywords = [k for k, score in kw_pairs]

        metadata = {
            "source": "lawphil_ra",
            "url": url,
            "doc_index": i,
            "keywords": keywords,
        }

        doc_id = f"lawphil-ra-{i}"
        docs.append(Document(text=text, metadata=metadata, doc_id=doc_id))

    print(f"[INGEST] Built {len(docs)} documents from {len(entries)} entries.")
    return docs


def build_and_persist_index(documents: List[Document]) -> None:
    """Chunk, embed with Ollama, build index, and persist."""
    os.makedirs(STORAGE_DIR, exist_ok=True)

    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        host=EMBED_HOST,
    )

    print(f"[EMBED] Using Ollama model: {EMBED_MODEL} @ {EMBED_HOST}")
    print(f"[SPLIT] chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"[SPLIT] Created {len(nodes)} nodes from {len(documents)} documents.")

    storage_context = StorageContext.from_defaults()
    print("[INDEX] Building VectorStoreIndex...")
    index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)

    print(f"[PERSIST] Saving index to: {STORAGE_DIR}")
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    print("[DONE] LawPhil RA index persisted successfully.")


# ============
# MAIN
# ============

def main():
    print("[CONFIG]")
    print(f"  JSON_PATH   = {JSON_PATH}")
    print(f"  STORAGE_DIR = {STORAGE_DIR}")
    print(f"  EMBED_MODEL = {EMBED_MODEL}")
    print(f"  EMBED_HOST  = {EMBED_HOST}")
    print("")

    entries = load_lawphil_json(JSON_PATH, max_items=500)
    docs = build_documents(entries)
    build_and_persist_index(docs)


if __name__ == "__main__":
    main()
