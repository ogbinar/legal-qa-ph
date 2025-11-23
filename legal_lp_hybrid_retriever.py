#!/usr/bin/env python3
"""
legal_lp_hybrid_retriever.py

Hybrid retriever for the LawPhil RA corpus.

Assumes you already ran lawphil_ingest_v1.py and created:
  STORAGE_DIR = "storage/lawphil-ra-v1"

Pipeline:
- Use LlamaIndex + Ollama embeddings (nomic-embed-text:v1.5) for dense retrieval.
- On the dense candidates, compute BM25 lexical scores.
- Combine dense + BM25 into a hybrid score:
    hybrid = alpha * dense_norm + (1 - alpha) * bm25_norm
- Return the top-k nodes ranked by hybrid score.

Dependencies:
  - ollama
  - llama-index-core
  - rank-bm25

Install rank_bm25 (if not yet installed):
  uv add rank-bm25

Usage:
  uv run legal_lp_hybrid_retriever.py
"""

from typing import List, Any, Optional, Tuple

import re

import ollama
from rank_bm25 import BM25Okapi

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr


# ============
# CONFIG
# ============

STORAGE_DIR = "storage/lawphil-ra-v1"

EMBED_MODEL = "nomic-embed-text:v1.5"
EMBED_HOST = "202.92.159.241:11434"

# Final number of nodes to return
DEFAULT_TOP_K = 5

# How many dense candidates to retrieve BEFORE BM25 reranking
DEFAULT_DENSE_CANDIDATES_K = 30

# Weight for dense vs BM25 in the hybrid score
# hybrid = ALPHA_DENSE * dense_norm + (1 - ALPHA_DENSE) * bm25_norm
ALPHA_DENSE = 0.7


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
# HELPERS
# ============

def _simple_tokenize(text: str) -> List[str]:
    """
    Very simple tokenizer for BM25:
    - lowercase
    - remove non-alphanumeric chars
    - split on whitespace
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def _min_max_normalize(scores: List[float]) -> List[float]:
    """
    Min-max normalize a list of scores to [0.0, 1.0].
    If all scores are equal, return [1.0, 1.0, ...].
    """
    if not scores:
        return []

    s_min = min(scores)
    s_max = max(scores)
    if s_max == s_min:
        return [1.0 for _ in scores]

    return [(s - s_min) / (s_max - s_min) for s in scores]


# ============
# HYBRID RETRIEVER
# ============

class LegalLPHybridRetriever:
    """
    Hybrid retriever over the LawPhil RA index.

    - Loads the persisted index from STORAGE_DIR.
    - Uses Ollama embeddings for dense retrieval (via LlamaIndex).
    - Uses BM25 (lexical) scoring on the dense candidates.
    - Combines dense + BM25 scores into a hybrid score.
    - Exposes retrieve(query, k) → list of nodes (hybrid-ranked).
    """

    def __init__(
        self,
        storage_dir: str = STORAGE_DIR,
        embed_model: str = EMBED_MODEL,
        embed_host: str = EMBED_HOST,
        default_k: int = DEFAULT_TOP_K,
        dense_candidates_k: int = DEFAULT_DENSE_CANDIDATES_K,
        alpha_dense: float = ALPHA_DENSE,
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
        self.dense_candidates_k = dense_candidates_k
        self.alpha_dense = alpha_dense

        print(f"[LegalLPHybridRetriever] Loaded index from {storage_dir}")
        print(f"[LegalLPHybridRetriever] Using embedding model {embed_model} via {embed_host}")
        print(f"[LegalLPHybridRetriever] default_k = {default_k}")
        print(f"[LegalLPHybridRetriever] dense_candidates_k = {dense_candidates_k}")
        print(f"[LegalLPHybridRetriever] alpha_dense = {alpha_dense}")

    def _dense_retrieve(self, query: str, k: int) -> List[Any]:
        """Dense retrieval using LlamaIndex retriever (returns NodeWithScore)."""
        retriever = self.index.as_retriever(similarity_top_k=k)
        results = retriever.retrieve(query)
        return results

    def _bm25_scores_for_candidates(
        self,
        query: str,
        candidates: List[Any],
    ) -> List[float]:
        """
        Compute BM25 lexical scores for the given candidate nodes.
        BM25 corpus is built from the candidate texts.
        """
        corpus_tokens = [_simple_tokenize(node.text) for node in candidates]
        query_tokens = _simple_tokenize(query)

        if not corpus_tokens:
            return [0.0] * len(candidates)

        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query_tokens)
        return list(scores)

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Any]:
        """
        Hybrid retrieve top-k most relevant nodes for a query.

        Steps:
          1) Dense retrieve k_dense candidates (self.dense_candidates_k).
          2) Compute BM25 scores over those candidates.
          3) Min-max normalize both dense and BM25 scores.
          4) Compute hybrid score = alpha * dense + (1 - alpha) * bm25.
          5) Sort by hybrid score and return top-k nodes.
        """
        if k is None:
            k = self.default_k

        # 1) Dense retrieval of a larger candidate set
        dense_candidates = self._dense_retrieve(query, k=self.dense_candidates_k)
        if not dense_candidates:
            return []

        # Extract dense scores (from LlamaIndex NodeWithScore)
        dense_scores = []
        for node in dense_candidates:
            # node.score is typically the similarity score; fallback to 0.0
            s = getattr(node, "score", 0.0)
            try:
                s = float(s)
            except Exception:
                s = 0.0
            dense_scores.append(s)

        # 2) BM25 lexical scores over candidate texts
        bm25_scores = self._bm25_scores_for_candidates(query, dense_candidates)

        # 3) Min-max normalize both
        dense_norm = _min_max_normalize(dense_scores)
        bm25_norm = _min_max_normalize(bm25_scores)

        # 4) Compute hybrid score
        alpha = self.alpha_dense
        hybrid_scores: List[float] = []
        for d, b in zip(dense_norm, bm25_norm):
            hybrid_scores.append(alpha * d + (1.0 - alpha) * b)

        # 5) Sort candidates by hybrid score (descending) and take top-k
        indexed_candidates: List[Tuple[float, Any]] = list(zip(hybrid_scores, dense_candidates))
        indexed_candidates.sort(key=lambda x: x[0], reverse=True)

        top_nodes = [node for _, node in indexed_candidates[:k]]

        # Optional: attach debug scores into node.metadata for inspection
        for (hyb, node), d_score, b_score in zip(indexed_candidates, dense_scores, bm25_scores):
            meta = getattr(node, "metadata", None)
            if isinstance(meta, dict):
                meta["dense_score"] = d_score
                meta["bm25_score"] = b_score
                meta["hybrid_score"] = hyb

        return top_nodes


# ============
# DEMO MAIN
# ============

def main():
    retriever = LegalLPHybridRetriever()

    query = "What is the Organic Act for the New Autonomous Region in Southern Philippines?"
    print(f"\n[QUERY] {query}\n")

    results = retriever.retrieve(query, k=5)

    for i, node in enumerate(results, 1):
        print(f"\n---- RESULT {i} ----")
        print(node.text[:800])  # truncate for readability
        print("\n[Metadata]")
        print(node.metadata)

    print("\n[INFO] Retrieved", len(results), "nodes with hybrid scoring.")


if __name__ == "__main__":
    main()
