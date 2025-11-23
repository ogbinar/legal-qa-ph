#!/usr/bin/env python3
"""
legal_lp_eval.py

Evaluation module for the LawPhil RA RAG system.

Now supports ablation study across multiple RAG variants, e.g.:
- dense_full       : dense retriever, full-context (RAG v1 baseline)
- hybrid_only      : hybrid retriever, full-context
- filter_only      : dense retriever, question-aware context filtering
- hybrid_filter    : hybrid retriever, context filtering (RAG v2 full)

Metrics covered:

Objective / deterministic
-------------------------
- Latency:
    - latency_seconds (end-to-end RAG call)
- Answer-level correctness:
    - lexical_precision, lexical_recall, lexical_f1 (gold vs RAG answer)
    - embed_cosine (cosine similarity of embeddings: gold vs RAG answer)
- Retrieval quality (requires gold doc info in QA JSONL):
    - retrieval_hit_at_k (per-sample recall@k; 1 if gold doc in retrieved set, else 0)
    - retrieval_precision_at_k (per-sample precision@k; for 1 relevant doc, hit/k)
    - retrieval_rank (1-based rank of gold doc, or None)
    - retrieval_mrr_contrib (1/rank or 0 if not found)
- Faithfulness proxy:
    - coverage_ratio (fraction of answer tokens found in retrieved context)
    - hallucination_score_objective = 1 - coverage_ratio
    - hallucinated_objective_flag (True if hallucination_score_objective >= threshold)

LLM-as-judge (qwen3:14b via Ollama)
-----------------------------------
- llm_relevance (0–1):
    "How well does the RAG answer match the gold/reference answer?"
- llm_faithfulness (0–1):
    "How well is the RAG answer supported by the retrieved context?"
- llm_retrieval_quality (0–1):
    "How well does the retrieved context contain the information needed?"
- llm_hallucination_flag:
    True if llm_faithfulness < LLM_HALLUCINATION_THRESHOLD

Dataset-level aggregates are computed and printed per variant, and
per-sample results are written as JSONL (one file per variant).

Run:
  uv run legal_lp_eval.py
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import ollama

from legal_lp_gen import LawPhilGenerator


# =====================
# CONFIG
# =====================

# Path to the JSONL file produced by legal_lp_qa_gen_serial.py
QA_PAIRS_PATH = "/projects/ai297-pa2/data/qa/lawphil_qa_pairs_serial.jsonl"

# Base path for evaluation results; variant name will be appended.
EVAL_RESULTS_BASE = "/projects/ai297-pa2/data/eval/lawphil_eval_results"

# How many QA pairs to evaluate (None = all)
MAX_SAMPLES: Optional[int] = 100

# Number of retrieved docs to include in judge context
MAX_DOCS_FOR_CONTEXT = 5

# LLM model and host for *judging* (LLM-as-judge)
EVAL_LLM_MODEL = "qwen3:14b"
EVAL_LLM_HOST = "202.92.159.241:11434"

# Embedding model for objective semantic similarity (gold vs RAG answer)
EMBED_MODEL = "nomic-embed-text:v1.5"
EMBED_HOST = "202.92.159.241:11434"

# Thresholds
OBJECTIVE_HALLUCINATION_THRESHOLD = 0.3  # if 30%+ of answer tokens are outside context
LLM_HALLUCINATION_THRESHOLD = 0.5        # if llm_faithfulness < 0.5 → hallucination


# =====================
# LLM Judge JSON schema
# =====================

EVAL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "relevance": {
            "type": "number",
            "description": (
                "0.0–1.0: how well the RAG answer matches the gold answer, "
                "ignoring minor wording differences."
            ),
        },
        "faithfulness": {
            "type": "number",
            "description": (
                "0.0–1.0: how well the RAG answer is supported by the retrieved context "
                "without hallucinating details."
            ),
        },
        "retrieval_quality": {
            "type": "number",
            "description": (
                "0.0–1.0: how well the retrieved context contains the information needed "
                "to answer the question."
            ),
        },
        "comments": {
            "type": "string",
            "description": "Short justification for the scores.",
        },
    },
    "required": ["relevance", "faithfulness", "retrieval_quality"],
}


# =====================
# Utility functions
# =====================

def _tokenize(text: str) -> List[str]:
    """Very simple whitespace + punctuation tokenization."""
    import re

    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def lexical_precision_recall_f1(gold: str, pred: str) -> Tuple[float, float, float]:
    """
    Compute token-level precision, recall, F1 between gold and predicted answers.

    - precision = overlap / |pred_tokens|
    - recall    = overlap / |gold_tokens|
    """
    from collections import Counter

    gold_tokens = _tokenize(gold)
    pred_tokens = _tokenize(pred)

    if not gold_tokens and not pred_tokens:
        return 1.0, 1.0, 1.0
    if not gold_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0

    gold_counts = Counter(gold_tokens)
    pred_counts = Counter(pred_tokens)

    overlap = 0
    for t, c in gold_counts.items():
        overlap += min(c, pred_counts.get(t, 0))

    if overlap == 0:
        return 0.0, 0.0, 0.0

    precision = overlap / max(1, sum(pred_counts.values()))
    recall = overlap / max(1, sum(gold_counts.values()))
    if precision + recall == 0:
        return 0.0, 0.0, 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Cosine similarity between two vectors (returns -1.0..1.0)."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def context_coverage_ratio(answer: str, context: str) -> float:
    """
    Fraction of unique answer tokens that appear in the context.
    A simple, deterministic proxy for faithfulness.

    coverage = |tokens(answer) ∩ tokens(context)| / |tokens(answer)|
    """
    ans_tokens = set(_tokenize(answer))
    ctx_tokens = set(_tokenize(context))
    if not ans_tokens:
        return 1.0
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


class EmbedClient:
    """Thin wrapper around Ollama's /embed for semantic similarity."""

    def __init__(self, model_name: str, host: str) -> None:
        self._client = ollama.Client(host)
        self._model_name = model_name

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embed(
            model=self._model_name,
            input=texts,
        )
        return resp["embeddings"]

    def embed_pair_similarity(self, a: str, b: str) -> float:
        if not a.strip() and not b.strip():
            return 1.0
        if not a.strip() or not b.strip():
            return 0.0
        try:
            vecs = self.embed([a, b])
            return cosine_similarity(vecs[0], vecs[1])
        except Exception as e:
            print("[EMBED WARN] Failed to compute similarity:", e)
            return 0.0


def load_qa_pairs(path: str, max_items: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load QA pairs from JSONL as produced by legal_lp_qa_gen_serial.py.

    Each line is expected to be:
        {
          "question": "...",
          "answer": "...",
          "citations": [...],
          "fact_type": "person" | "event" | ...,
          "gold_url": "...",
          "gold_doc_index": 42,
          "gold_source": "lawphil_ra",
          "gold_node_id": "node-uuid-or-none"
        }
    """
    pairs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pairs.append(obj)
            if max_items is not None and len(pairs) >= max_items:
                break

    print(f"[EVAL] Loaded {len(pairs)} QA pairs from {path}")
    return pairs


def save_eval_results_to_jsonl(results: List[Dict[str, Any]], path: str) -> None:
    """Save per-sample evaluation results to JSONL."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[EVAL] Saved {len(results)} per-sample results to {path}")


def clamp_01(val: Any) -> float:
    """Clamp a value to [0.0, 1.0] after casting to float."""
    try:
        x = float(val)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, x))


# =====================
# Evaluator class (now variant-aware)
# =====================

class LawPhilRAGEvaluator:
    """
    Evaluator for the LawPhil RAG system, parameterized by a generator variant.

    Objective metrics:
      - latency_seconds
      - lexical_precision, lexical_recall, lexical_f1 (gold vs RAG answer)
      - embed_cosine (gold vs RAG answer; from nomic-embed-text)
      - retrieval_hit_at_k, retrieval_precision_at_k, retrieval_rank, retrieval_mrr_contrib
      - coverage_ratio (answer vs context)
      - hallucination_score_objective = 1 - coverage_ratio
      - hallucinated_objective_flag

    LLM-as-judge metrics (qwen3:14b):
      - llm_relevance
      - llm_faithfulness
      - llm_retrieval_quality
      - llm_hallucination_flag (True if llm_faithfulness < LLM_HALLUCINATION_THRESHOLD)
    """

    def __init__(
        self,
        variant_name: str,
        generator: LawPhilGenerator,
        qa_pairs_path: str = QA_PAIRS_PATH,
        eval_llm_model: str = EVAL_LLM_MODEL,
        eval_llm_host: str = EVAL_LLM_HOST,
        max_docs_for_context: int = MAX_DOCS_FOR_CONTEXT,
        embed_model: str = EMBED_MODEL,
        embed_host: str = EMBED_HOST,
    ) -> None:
        # Variant metadata
        self.variant_name = variant_name

        # RAG generator (this encodes dense vs hybrid, filtering, etc.)
        self.generator = generator

        # Synthetic QA set
        self.qa_pairs = load_qa_pairs(qa_pairs_path, max_items=MAX_SAMPLES)

        # Judge client (LLM-as-judge)
        self.eval_model = eval_llm_model
        self.eval_client = ollama.Client(eval_llm_host)

        self.max_docs_for_context = max_docs_for_context

        # Embedding client for objective semantic similarity
        self.embed_client = EmbedClient(embed_model, embed_host)

    # ---------- context formatting for judge & coverage ----------

    def _format_context_for_eval(self, nodes: List[Any]) -> str:
        """
        Concatenate up to max_docs_for_context nodes into a single context string
        for the judge model and objective coverage computation.
        """
        parts: List[str] = []
        for i, node in enumerate(nodes[: self.max_docs_for_context], 1):
            meta = node.metadata or {}
            url = meta.get("url", "")
            doc_index = meta.get("doc_index", "")
            header = f"[DOC{i}] url={url}, doc_index={doc_index}"
            body = node.text
            parts.append(f"{header}\n{body}")
        return "\n\n".join(parts)

    # ---------- retrieval objective metrics ----------

    @staticmethod
    def _find_gold_rank(
        nodes: List[Any],
        gold_url: Optional[str],
        gold_doc_index: Optional[Any],
    ) -> Tuple[Optional[int], int]:
        """
        Find the rank (1-based) of the gold document among retrieved nodes.

        Returns (rank, k_used)
        - rank: 1..k if found, None if not found or no gold info
        - k_used: len(nodes)
        """
        if gold_url is None and gold_doc_index is None:
            return None, len(nodes)

        def _norm(val: Any) -> Optional[str]:
            if val is None:
                return None
            return str(val).strip()

        gold_url_norm = _norm(gold_url)
        gold_idx_norm = _norm(gold_doc_index)

        for i, node in enumerate(nodes, 1):
            meta = node.metadata or {}
            url = _norm(meta.get("url"))
            idx = _norm(meta.get("doc_index"))
            match_url = gold_url_norm is not None and url == gold_url_norm
            match_idx = gold_idx_norm is not None and idx == gold_idx_norm
            # If both provided, require both; otherwise match whichever is present
            if gold_url_norm is not None and gold_idx_norm is not None:
                if match_url and match_idx:
                    return i, len(nodes)
            elif match_url or match_idx:
                return i, len(nodes)

        return None, len(nodes)

    # ---------- judge prompt ----------

    def _build_eval_messages(
        self,
        question: str,
        gold_answer: str,
        rag_answer: str,
        context: str,
    ) -> List[Dict[str, str]]:
        """
        Build messages for the LLM judge.

        The judge sees:
          - question
          - gold answer
          - RAG answer
          - retrieved context
        and outputs relevance / faithfulness / retrieval_quality in [0, 1].
        """
        system_prompt = (
            "You are an expert evaluator of legal question-answering systems. "
            "You will evaluate answers about Philippine statutes.\n\n"
            "You must output three scores between 0.0 and 1.0:\n"
            "- relevance: how well the RAG answer matches the gold (reference) answer.\n"
            "- faithfulness: how well the RAG answer is supported by the retrieved context, "
            "  without hallucinating details.\n"
            "- retrieval_quality: how well the retrieved context contains the information "
            "  needed to answer the question.\n\n"
            "Be strict but fair. 0.0 = completely wrong, 1.0 = excellent."
        )

        user_prompt = f"""Evaluate the following RAG answer.

Variant:
{self.variant_name}

Question:
{question}

Ground-truth (reference) answer:
{gold_answer}

RAG system answer:
{rag_answer}

Retrieved context from statutes:
{context}

Instructions:
- relevance: 1.0 if the RAG answer essentially expresses the same meaning as the reference;
  lower if it misses key information, adds incorrect info, or answers a different question.
- faithfulness: 1.0 if everything in the RAG answer can be supported by the retrieved context,
  with no hallucinations or contradictions.
- retrieval_quality: 1.0 if the retrieved context clearly contains the necessary information
  to answer the question; lower if the context is missing key parts or is mostly irrelevant.

Return your evaluation as a single JSON object like:
{{
  "relevance": 0.0-1.0,
  "faithfulness": 0.0-1.0,
  "retrieval_quality": 0.0-1.0,
  "comments": "short explanation"
}}

Do NOT include any text outside of this JSON object.
"""
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _judge_metrics(
        self,
        question: str,
        gold_answer: str,
        rag_answer: str,
        nodes: List[Any],
    ) -> Dict[str, Any]:
        """
        Call the LLM judge (qwen3:14b) to score relevance, faithfulness, and retrieval_quality.

        Returns:
            {
              "llm_relevance": float,
              "llm_faithfulness": float,
              "llm_retrieval_quality": float,
              "judge_comments": str,
              "llm_hallucination_flag": bool,
            }
        """
        context = self._format_context_for_eval(nodes)
        messages = self._build_eval_messages(question, gold_answer, rag_answer, context)

        try:
            response = self.eval_client.chat(
                model=self.eval_model,
                messages=messages,
                format=EVAL_SCHEMA,
                options={"temperature": 0},
            )
            raw = response["message"]["content"]
            parsed = json.loads(raw)
        except Exception as e:
            print(f"[JUDGE WARN] [{self.variant_name}] Failed to get/parse eval JSON, defaulting to 0.0:", e)
            return {
                "llm_relevance": 0.0,
                "llm_faithfulness": 0.0,
                "llm_retrieval_quality": 0.0,
                "judge_comments": f"parse_error: {e}",
                "llm_hallucination_flag": True,
            }

        llm_rel = clamp_01(parsed.get("relevance", 0.0))
        llm_faith = clamp_01(parsed.get("faithfulness", 0.0))
        llm_retq = clamp_01(parsed.get("retrieval_quality", 0.0))
        comments = str(parsed.get("comments", "")).strip()
        llm_halluc = llm_faith < LLM_HALLUCINATION_THRESHOLD

        return {
            "llm_relevance": llm_rel,
            "llm_faithfulness": llm_faith,
            "llm_retrieval_quality": llm_retq,
            "judge_comments": comments,
            "llm_hallucination_flag": llm_halluc,
        }

    # ---------- per-sample evaluation ----------

    def evaluate_single_pair(self, qa: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate the RAG system on a single QA pair.

        qa:
          {
            "question": "...",
            "answer": "...",        # ground-truth synthetic answer
            "citations": [...],
            "fact_type": "person" | ...,
            "gold_url": "...",
            "gold_doc_index": 42,
            "gold_source": "lawphil_ra",
            "gold_node_id": "..."   # optional
          }

        Returns per-sample dict with all metrics and raw texts.
        """
        question = str(qa.get("question", "")).strip()
        gold_answer = str(qa.get("answer", "")).strip()
        fact_type = str(qa.get("fact_type", "other") or "other").strip()

        if not question:
            raise ValueError("QA pair missing 'question'")

        # Optional gold doc info for objective retrieval metrics
        gold_url = qa.get("gold_url")
        gold_doc_index = qa.get("gold_doc_index")
        gold_source = qa.get("gold_source")
        gold_node_id = qa.get("gold_node_id")

        # 1) Measure latency & run RAG generator
        t0 = time.perf_counter()
        result = self.generator.generate_answer(question)
        t1 = time.perf_counter()

        latency = t1 - t0  # seconds
        rag_answer = str(result.get("answer", "")).strip()
        nodes = result.get("nodes", []) or []

        # 2) Objective: lexical precision, recall, F1 vs gold answer
        lex_prec, lex_rec, lex_f1 = lexical_precision_recall_f1(gold_answer, rag_answer)

        # 3) Objective: embedding cosine similarity (gold vs RAG answer)
        embed_cos = self.embed_client.embed_pair_similarity(gold_answer, rag_answer)

        # 4) Objective: retrieval rank + hit@k / precision@k / MRR (if gold doc info present)
        rank, k_used = self._find_gold_rank(nodes, gold_url, gold_doc_index)
        if rank is not None:
            retrieval_hit_at_k = 1.0
            # assuming 1 relevant doc for this QA pair → precision@k = hit/k
            retrieval_precision_at_k = 1.0 / max(1, k_used)
            retrieval_mrr_contrib = 1.0 / rank
        else:
            retrieval_hit_at_k = 0.0
            retrieval_precision_at_k = 0.0
            retrieval_mrr_contrib = 0.0

        # 5) Objective: context coverage & hallucination score
        context_for_cov = self._format_context_for_eval(nodes)
        cov_ratio = context_coverage_ratio(rag_answer, context_for_cov)
        halluc_score_obj = 1.0 - cov_ratio
        halluc_flag_obj = halluc_score_obj >= OBJECTIVE_HALLUCINATION_THRESHOLD

        # 6) LLM-as-judge: relevance / faithfulness / retrieval_quality
        judge_scores = self._judge_metrics(question, gold_answer, rag_answer, nodes)

        return {
            "variant_name": self.variant_name,

            "question": question,
            "gold_answer": gold_answer,
            "rag_answer": rag_answer,
            "fact_type": fact_type,

            # gold metadata from QA generation
            "gold_url": gold_url,
            "gold_doc_index": gold_doc_index,
            "gold_source": gold_source,
            "gold_node_id": gold_node_id,

            # latency
            "latency_seconds": latency,

            # objective answer similarity
            "lexical_precision": lex_prec,
            "lexical_recall": lex_rec,
            "lexical_f1": lex_f1,
            "embed_cosine": embed_cos,

            # objective retrieval metrics
            "retrieval_hit_at_k": retrieval_hit_at_k,
            "retrieval_precision_at_k": retrieval_precision_at_k,
            "retrieval_rank": rank,
            "retrieval_k_used": k_used,
            "retrieval_mrr_contrib": retrieval_mrr_contrib,

            # objective faithfulness proxy & hallucination
            "coverage_ratio": cov_ratio,
            "hallucination_score_objective": halluc_score_obj,
            "hallucinated_objective_flag": halluc_flag_obj,

            # llm-as-judge metrics
            "llm_relevance": judge_scores["llm_relevance"],
            "llm_faithfulness": judge_scores["llm_faithfulness"],
            "llm_retrieval_quality": judge_scores["llm_retrieval_quality"],
            "llm_hallucination_flag": judge_scores["llm_hallucination_flag"],
            "judge_comments": judge_scores.get("judge_comments", ""),
        }

    # ---------- dataset-level evaluation ----------

    def evaluate_dataset(self) -> Dict[str, Any]:
        """
        Run evaluation over the loaded QA pairs.

        Returns a dict with:
            {
              "variant_name": str,
              "num_samples": int,
              "metrics": { ... aggregate metrics ... },
              "per_sample": [ ... per-sample dicts ... ],
            }
        """
        results: List[Dict[str, Any]] = []

        for i, qa in enumerate(self.qa_pairs, 1):
            print(f"[EVAL] [{self.variant_name}] Evaluating sample {i}/{len(self.qa_pairs)}")
            try:
                res = self.evaluate_single_pair(qa)
                results.append(res)
            except Exception as e:
                print(f"[WARN] [{self.variant_name}] Failed on sample {i}: {e}")

        if not results:
            raise RuntimeError(f"No evaluation results produced for variant {self.variant_name}.")

        def _collect(key: str) -> List[float]:
            vals: List[float] = []
            for r in results:
                v = r.get(key)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            return vals

        latencies = _collect("latency_seconds")
        lex_precs = _collect("lexical_precision")
        lex_recs = _collect("lexical_recall")
        lex_f1s = _collect("lexical_f1")
        embs = _collect("embed_cosine")
        hits = _collect("retrieval_hit_at_k")
        precs_at_k = _collect("retrieval_precision_at_k")
        mrrs = _collect("retrieval_mrr_contrib")
        covs = _collect("coverage_ratio")
        halluc_scores = _collect("hallucination_score_objective")
        llm_rels = _collect("llm_relevance")
        llm_faiths = _collect("llm_faithfulness")
        llm_retrqs = _collect("llm_retrieval_quality")

        # flags for rates
        halluc_flags_obj = [bool(r.get("hallucinated_objective_flag")) for r in results]
        halluc_flags_llm = [bool(r.get("llm_hallucination_flag")) for r in results]

        def p95(values: List[float]) -> float:
            if not values:
                return 0.0
            sorted_vals = sorted(values)
            idx = int(math.ceil(0.95 * len(sorted_vals))) - 1
            idx = max(0, min(idx, len(sorted_vals) - 1))
            return sorted_vals[idx]

        def avg(values: List[float]) -> float:
            return statistics.mean(values) if values else 0.0

        def rate(flags: List[bool]) -> float:
            if not flags:
                return 0.0
            return sum(1 for x in flags if x) / len(flags)

        metrics = {
            # latency
            "latency_avg": avg(latencies),
            "latency_p95": p95(latencies),
            # answer correctness (precision, recall, F1)
            "lexical_precision_avg": avg(lex_precs),
            "lexical_recall_avg": avg(lex_recs),
            "lexical_f1_avg": avg(lex_f1s),
            "embed_cosine_avg": avg(embs),
            # retrieval metrics (only meaningful if gold doc info exists in QA set)
            "retrieval_hit_at_k_avg": avg(hits),
            "retrieval_precision_at_k_avg": avg(precs_at_k),
            "retrieval_mrr": avg(mrrs),
            # objective faithfulness proxy & hallucination
            "coverage_ratio_avg": avg(covs),
            "hallucination_score_objective_avg": avg(halluc_scores),
            "hallucination_rate_objective": rate(halluc_flags_obj),
            # llm-as-judge
            "llm_relevance_avg": avg(llm_rels),
            "llm_faithfulness_avg": avg(llm_faiths),
            "llm_retrieval_quality_avg": avg(llm_retrqs),
            "llm_hallucination_rate": rate(halluc_flags_llm),
        }

        return {
            "variant_name": self.variant_name,
            "num_samples": len(results),
            "metrics": metrics,
            "per_sample": results,
        }


# =====================
# Main: ablation study
# =====================

def main():
    print("[EVAL] Starting LawPhil RAG ablation evaluation...")

    # Define ablation variants:
    #  - dense_full:       dense retriever, no context filter
    #  - hybrid_only:      hybrid retriever, no context filter
    #  - filter_only:      dense retriever, with context filtering
    #  - hybrid_filter:    hybrid retriever, with context filtering (RAG v2)
    variants = {
        "dense_full": {
            "use_hybrid_retriever": False,
            "use_context_filter": False,
        },
        "hybrid_only": {
            "use_hybrid_retriever": True,
            "use_context_filter": False,
        },
        "filter_only": {
            "use_hybrid_retriever": False,
            "use_context_filter": True,
        },
        "hybrid_filter": {
            "use_hybrid_retriever": True,
            "use_context_filter": True,
        },
    }

    all_variant_summaries: Dict[str, Dict[str, Any]] = {}

    for variant_name, cfg in variants.items():
        print(f"\n[EVAL] === Variant: {variant_name} ===")
        # Construct generator for this variant
        generator = LawPhilGenerator(
            top_k=5,
            use_hybrid_retriever=cfg["use_hybrid_retriever"],
            use_context_filter=cfg["use_context_filter"],
            max_sentences_total=20,
        )

        evaluator = LawPhilRAGEvaluator(
            variant_name=variant_name,
            generator=generator,
        )

        eval_result = evaluator.evaluate_dataset()

        # Save per-sample details for this variant
        results_path = f"{EVAL_RESULTS_BASE}.{variant_name}.jsonl"
        save_eval_results_to_jsonl(eval_result["per_sample"], results_path)

        # Print aggregate metrics for this variant
        print(f"\n[EVAL] Aggregate metrics over {eval_result['num_samples']} samples "
              f"for variant '{variant_name}':")
        for k, v in eval_result["metrics"].items():
            print(f"  {k}: {v:.4f}")

        all_variant_summaries[variant_name] = eval_result["metrics"]

    # Optional: print a compact summary across variants (for eyeballing)
    print("\n[EVAL] === Summary across variants (key metrics) ===")
    key_metrics = [
        "lexical_f1_avg",
        "embed_cosine_avg",
        "llm_relevance_avg",
        "llm_faithfulness_avg",
        "hallucination_rate_objective",
        "llm_hallucination_rate",
        "latency_avg",
    ]
    for variant_name in variants.keys():
        metrics = all_variant_summaries.get(variant_name, {})
        print(f"\nVariant: {variant_name}")
        for key in key_metrics:
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")


if __name__ == "__main__":
    main()
