#!/usr/bin/env python3
"""
legal_lp_dense_retriever.py

Simple dense retriever for the LawPhil RA corpus.

Assumes you already ran lawphil_ingest_v1.py and created:
  STORAGE_DIR = "storage/lawphil-ra-v1"

Uses:
- Ollama embeddings (nomic-embed-text:v1.5) for query side
- LlamaIndex VectorStoreIndex loaded from disk
"""

from typing import List, Any, Optional

import ollama
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr


# ============
# CONFIG
# ============

STORAGE_DIR = "storage/lawphil-ra-v1"

EMBED_MODEL = "nomic-embed-text:v1.5"
EMBED_HOST = "202.92.159.241:11434"

DEFAULT_TOP_K = 5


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
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)


# ============
# DENSE RETRIEVER
# ============

class LegalLPDenseRetriever:
    """
    Simple dense retriever over the LawPhil RA index.

    - Loads the persisted index from STORAGE_DIR.
    - Uses Ollama embeddings for query encoding.
    - Exposes retrieve(query, k) → list of nodes.
    """

    def __init__(
        self,
        storage_dir: str = STORAGE_DIR,
        embed_model: str = EMBED_MODEL,
        embed_host: str = EMBED_HOST,
        default_k: int = DEFAULT_TOP_K,
    ) -> None:
        # Set embedding model globally for LlamaIndex
        Settings.embed_model = OllamaEmbedding(
            model_name=embed_model,
            host=embed_host,
        )

        # Load stored index
        storage_ctx = StorageContext.from_defaults(persist_dir=storage_dir)
        self.index = load_index_from_storage(storage_ctx)

        self.default_k = default_k

        print(f"[LegalLPDenseRetriever] Loaded index from {storage_dir}")
        print(f"[LegalLPDenseRetriever] Using embedding model {embed_model} via {embed_host}")
        print(f"[LegalLPDenseRetriever] default_k = {default_k}")

    def retrieve(self, query: str, k: Optional[int] = None):
        """Retrieve top-k most similar nodes for a query."""
        if k is None:
            k = self.default_k

        retriever = self.index.as_retriever(similarity_top_k=k)
        results = retriever.retrieve(query)
        return results


# ============
# DEMO MAIN
# ============

def main():
    retriever = LegalLPDenseRetriever()

    query = "What does Republic Act No. 905 authorize the President of the Philippines to do?"
    print(f"\n[QUERY] {query}\n")

    results = retriever.retrieve(query, k=5)

    for i, node in enumerate(results, 1):
        print(f"\n---- RESULT {i} ----")
        print(node.text[:800])  # truncate for readability
        print("\n[Metadata]")
        print(node.metadata)


if __name__ == "__main__":
    main()
