#!/usr/bin/env python3
"""
evaluate.py

Evaluation script for the Philippine Constitution RAG system.

- Uses Chroma DB built from sample-data.txt
- Embeddings: nomic-embed-text:v1.5 via Ollama
- LLM: gemma3:1b via Ollama
- Runs 20 benchmark questions and computes:
    * Accuracy (keyword-based proxy)
    * Faithfulness / groundedness (keyword overlap with context)
    * Retrieval precision & recall (based on expected article/section/keywords)
    * Hallucination frequency (simple heuristic)
- Dumps detailed results to eval_results.csv for qualitative analysis.
"""

from typing import List, Dict, Any, Optional
import textwrap
import csv
import statistics

import ollama
import chromadb

# -----------------------------
# Config
# -----------------------------

DB_PATH = "phil_const_chroma_ollama"
COLLECTION_NAME = "philippine_constitution"
EMBED_MODEL = "nomic-embed-text:v1.5"
#LLM_MODEL = "gemma3:1b"
LLM_MODEL = "gemma2:2b"
LLM_MODEL = "gemma3:4b"

ollama_client = ollama.Client('202.92.159.241:11434')
ollama_client.pull(EMBED_MODEL)
ollama_client.pull(LLM_MODEL)


TOP_K = 5  # retrieved chunks

VERBOSE_PER_CASE = True   # print per-question details
TRUNCATE_CONTEXT_CHARS = 250
TRUNCATE_ANSWER_CHARS = 400

# -----------------------------
# Benchmark questions
# -----------------------------
# expected_articles: list of Roman numerals (as strings), if known
# expected_sections: list of ints, if you want to be specific (optional)
# expected_keywords: list of lowercase keywords we expect in a correct answer

BENCHMARKS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "question": "What rights are guaranteed under Article III, Section 1 of the Bill of Rights?",
        "expected_articles": ["III"],
        "expected_sections": [1],
        "expected_keywords": ["due process", "equal protection"],
    },
    {
        "id": 2,
        "question": "What does the Constitution say about freedom of speech?",
        "expected_articles": ["III"],
        "expected_sections": [4],
        "expected_keywords": ["freedom of speech", "expression", "press"],
    },
    {
        "id": 3,
        "question": "Under what conditions can the President declare martial law?",
        "expected_articles": ["VII"],
        "expected_sections": [18],
        "expected_keywords": ["martial law", "invasion", "rebellion"],
    },
    {
        "id": 4,
        "question": "What is the principle of separation of Church and State in the Constitution?",
        "expected_articles": ["II"],
        "expected_sections": [6],
        "expected_keywords": ["separation of church and state"],
    },
    {
        "id": 5,
        "question": "What are the constitutional qualifications for the President of the Philippines?",
        "expected_articles": ["VII"],
        "expected_sections": [2],
        "expected_keywords": ["natural-born citizen", "forty", "registered voter", "ten years"],
    },
    {
        "id": 6,
        "question": "What does the Constitution say about the right to information on matters of public concern?",
        "expected_articles": ["III"],
        "expected_sections": [7],
        "expected_keywords": ["right to information", "matters of public concern"],
    },
    {
        "id": 7,
        "question": "How does the Constitution protect the privacy of communication and correspondence?",
        "expected_articles": ["III"],
        "expected_sections": [3],
        "expected_keywords": ["privacy of communication", "correspondence", "warrant"],
    },
    {
        "id": 8,
        "question": "What is the role of the Armed Forces of the Philippines according to the Constitution?",
        "expected_articles": ["II"],
        "expected_sections": [3],
        "expected_keywords": ["protector of the people", "state"],
    },
    {
        "id": 9,
        "question": "What is the constitutional policy on the family and the youth?",
        "expected_articles": ["II"],
        "expected_sections": [12, 13],
        "expected_keywords": ["family", "youth"],
    },
    {
        "id": 10,
        "question": "What does the Constitution say about the national territory of the Philippines?",
        "expected_articles": ["I"],
        "expected_sections": [],
        "expected_keywords": ["national territory"],
    },
    {
        "id": 11,
        "question": "What is the constitutional policy on labor and workers' rights?",
        "expected_articles": ["II", "XIII"],
        "expected_sections": [],
        "expected_keywords": ["labor", "workers", "just and humane", "living wage"],
    },
    {
        "id": 12,
        "question": "What is the role of the Commission on Elections (COMELEC) under the Constitution?",
        "expected_articles": ["IX"],
        "expected_sections": [],
        "expected_keywords": ["commission on elections", "enforce", "administer"],
    },
    {
        "id": 13,
        "question": "How does the Constitution ensure judicial independence?",
        "expected_articles": ["VIII"],
        "expected_sections": [],
        "expected_keywords": ["judicial power", "supreme court", "tenure", "independence"],
    },
    {
        "id": 14,
        "question": "What is the right against self-incrimination under the Constitution?",
        "expected_articles": ["III"],
        "expected_sections": [17],
        "expected_keywords": ["self-incrimination", "compelled", "witness against himself"],
    },
    {
        "id": 15,
        "question": "What is the constitutional right to bail?",
        "expected_articles": ["III"],
        "expected_sections": [13],
        "expected_keywords": ["bail", "before conviction", "capital offenses"],
    },
    {
        "id": 16,
        "question": "What does the Constitution say about the right to education?",
        "expected_articles": ["XIV"],
        "expected_sections": [],
        "expected_keywords": ["right to quality education", "accessible to all"],
    },
    {
        "id": 17,
        "question": "How does the Constitution address the rights of indigenous cultural communities?",
        "expected_articles": ["II", "XII"],
        "expected_sections": [],
        "expected_keywords": ["indigenous cultural communities", "rights"],
    },
    {
        "id": 18,
        "question": "What is the constitutional policy on the environment and a balanced and healthful ecology?",
        "expected_articles": ["II"],
        "expected_sections": [16],
        "expected_keywords": ["balanced and healthful ecology"],
    },
    {
        "id": 19,
        "question": "What protections does the Constitution give to workers regarding just and humane conditions of work?",
        "expected_articles": ["XIII", "II"],
        "expected_sections": [],
        "expected_keywords": ["just and humane conditions of work"],
    },
    {
        "id": 20,
        "question": "What does the Constitution say about the autonomy of local governments?",
        "expected_articles": ["X"],
        "expected_sections": [],
        "expected_keywords": ["local government units", "autonomous"],
    },
]


# -----------------------------
# Core RAG utilities
# -----------------------------

def load_collection(
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
):
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(name=collection_name)
    return collection


def embed_query(query: str, model_name: str = EMBED_MODEL) -> List[float]:
    resp = ollama_client.embeddings(model=model_name, prompt=query)
    return resp["embedding"]


def retrieve_context(
    collection,
    query: str,
    top_k: int = TOP_K,
) -> List[Dict[str, Any]]:
    q_emb = embed_query(query)
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
    )
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    chunks = []
    for doc, meta in zip(docs, metas):
        chunks.append({
            "text": doc,
            "metadata": meta,
        })
    return chunks


def format_context_for_prompt(chunks: List[Dict[str, Any]]) -> str:
    formatted = []
    for i, ch in enumerate(chunks, start=1):
        md = ch.get("metadata") or {}
        article = md.get("article", "")
        section = md.get("section", "")
        article_title = md.get("article_title", "")
        section_title = md.get("section_title", "")

        header_parts = []
        if article:
            header_parts.append(f"Article {article}")
        if article_title:
            header_parts.append(f"“{article_title}”")
        if section:
            header_parts.append(f"Section {section}")
        if section_title:
            header_parts.append(f"– {section_title}")

        header = " | ".join(header_parts) if header_parts else f"Source {i}"

        formatted.append(f"### {header}\n{ch['text']}")
    return "\n\n".join(formatted)


def build_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    context_block = format_context_for_prompt(chunks)
    instructions = """
    You are a helpful legal assistant specializing in the 1987 Constitution of the Republic of the Philippines.

    Using ONLY the context provided below, answer the user's question as clearly and accurately as possible.
    - If the answer is not explicitly supported by the context, say you cannot find it in the given excerpts.
    - Where relevant, mention Article and Section numbers from the context.
    - Keep the answer concise but complete.
    """
    prompt = f"""{textwrap.dedent(instructions).strip()}

--------------------
CONTEXT:
--------------------
{context_block}

--------------------
QUESTION:
{question}

--------------------
ANSWER:"""
    return prompt


def call_llm(prompt: str, model_name: str = LLM_MODEL) -> str:
    resp = ollama_client.chat(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a precise legal assistant for the Philippine Constitution.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return resp["message"]["content"]


# -----------------------------
# Metric helpers
# -----------------------------

def is_retrieved_chunk_relevant(
    chunk: Dict[str, Any],
    case: Dict[str, Any],
) -> bool:
    """Heuristic: relevant if article/section match OR keywords overlap."""
    md = chunk.get("metadata") or {}
    text_lower = chunk["text"].lower()

    exp_articles = case.get("expected_articles") or []
    exp_sections = case.get("expected_sections") or []
    exp_keywords = case.get("expected_keywords") or []

    article = md.get("article")
    section = md.get("section")

    # Article / section signal
    if article and article in exp_articles:
        if not exp_sections:
            return True
        # if specific sections defined, check them
        if section in exp_sections:
            return True

    # Keyword overlap signal
    for kw in exp_keywords:
        if kw and kw.lower() in text_lower:
            return True

    return False


def compute_retrieval_metrics(
    retrieved: List[Dict[str, Any]],
    case: Dict[str, Any],
) -> Dict[str, Optional[float]]:
    if not retrieved:
        return {"precision": None, "recall": None}

    relevant_flags = [is_retrieved_chunk_relevant(ch, case) for ch in retrieved]
    relevant_count = sum(relevant_flags)
    total_retrieved = len(retrieved)

    precision = relevant_count / total_retrieved if total_retrieved > 0 else None

    # Approximate recall: denominator = number of expected articles (or 1 if none specified)
    exp_articles = case.get("expected_articles") or []
    denom = len(set(exp_articles)) if exp_articles else 1
    recall = relevant_count / denom if denom > 0 else None

    return {"precision": precision, "recall": recall}


def compute_accuracy(
    answer: str,
    case: Dict[str, Any],
) -> Optional[float]:
    """Very rough proxy: 1 if ALL expected keywords appear in answer, else 0."""
    exp_keywords = case.get("expected_keywords") or []
    if not exp_keywords:
        return None

    ans_lower = answer.lower()
    if all(kw.lower() in ans_lower for kw in exp_keywords):
        return 1.0
    return 0.0


def compute_faithfulness(
    answer: str,
    retrieved: List[Dict[str, Any]],
    case: Dict[str, Any],
) -> Optional[float]:
    """
    Proxy: check if the expected keywords that appear in the answer
    are also present in the retrieved context.
    """
    exp_keywords = case.get("expected_keywords") or []
    if not exp_keywords or not retrieved:
        return None

    ans_lower = answer.lower()
    context_text = " ".join(ch["text"] for ch in retrieved).lower()

    # Which expected keywords appear in the answer?
    in_answer = [kw for kw in exp_keywords if kw.lower() in ans_lower]
    if not in_answer:
        return None

    # Are all of those also present in the context?
    if all(kw.lower() in context_text for kw in in_answer):
        return 1.0
    return 0.0


def compute_hallucination_flag(
    accuracy: Optional[float],
    faithfulness: Optional[float],
) -> Optional[float]:
    """
    Very rough heuristic:
    - Flag as hallucination (1) if accuracy == 0 and faithfulness == 0
    - Otherwise 0
    """
    if accuracy is None or faithfulness is None:
        return None
    if accuracy == 0.0 and faithfulness == 0.0:
        return 1.0
    return 0.0


# -----------------------------
# Single-case evaluation
# -----------------------------

def evaluate_case(
    case: Dict[str, Any],
    collection,
) -> Dict[str, Any]:
    qid = case["id"]
    question = case["question"]

    if VERBOSE_PER_CASE:
        print("\n" + "=" * 80)
        print(f"[CASE {qid}] {question}")
        print("=" * 80)

    # 1) Retrieval
    retrieved = retrieve_context(collection, question, top_k=TOP_K)

    # 2) Build prompt + generate answer
    prompt = build_prompt(question, retrieved)
    answer = call_llm(prompt)

    # 3) Metrics
    ret_metrics = compute_retrieval_metrics(retrieved, case)
    acc = compute_accuracy(answer, case)
    faith = compute_faithfulness(answer, retrieved, case)
    halluc = compute_hallucination_flag(acc, faith)

    # For logging
    if VERBOSE_PER_CASE:
        print("\n[RETRIEVED CONTEXT HEADS]")
        for i, ch in enumerate(retrieved, start=1):
            md = ch.get("metadata") or {}
            article = md.get("article", "")
            section = md.get("section", "")
            print(f"  - Chunk {i}: Article={article}, Section={section}")
            snippet = ch["text"][:TRUNCATE_CONTEXT_CHARS]
            if len(ch["text"]) > TRUNCATE_CONTEXT_CHARS:
                snippet += "..."
            print("    ", snippet.replace("\n", " "))

        print("\n[ANSWER]")
        ans_snip = answer[:TRUNCATE_ANSWER_CHARS]
        if len(answer) > TRUNCATE_ANSWER_CHARS:
            ans_snip += "..."
        print(ans_snip)

        print("\n[METRICS]")
        print(f"  Accuracy (proxy):           {acc}")
        print(f"  Faithfulness (proxy):       {faith}")
        print(f"  Retrieval precision:        {ret_metrics['precision']}")
        print(f"  Retrieval recall (approx):  {ret_metrics['recall']}")
        print(f"  Hallucination flag (proxy): {halluc}")

    # Compact record for CSV / summary
    record = {
        "id": qid,
        "question": question,
        "answer": answer,
        "accuracy": acc,
        "faithfulness": faith,
        "retrieval_precision": ret_metrics["precision"],
        "retrieval_recall": ret_metrics["recall"],
        "hallucination_flag": halluc,
    }

    # Also keep retrieved article/section info for later analysis
    for i, ch in enumerate(retrieved, start=1):
        md = ch.get("metadata") or {}
        record[f"retrieved_{i}_article"] = md.get("article", "")
        record[f"retrieved_{i}_section"] = md.get("section", "")

    return record


# -----------------------------
# Run all & summarize
# -----------------------------

def summarize_metric(name: str, values: List[Optional[float]]):
    clean_vals = [v for v in values if v is not None]
    if not clean_vals:
        print(f"{name}: no data")
        return
    mean_val = statistics.mean(clean_vals)
    print(f"{name}: mean={mean_val:.3f}, n={len(clean_vals)}")


def main():
    print("Loading Chroma collection...")
    collection = load_collection()
    print("Running evaluation on benchmark questions...\n")

    results: List[Dict[str, Any]] = []

    for case in BENCHMARKS:
        rec = evaluate_case(case, collection)
        results.append(rec)

    # Write CSV for qualitative & error analysis
    out_path = "eval_results.csv"
    fieldnames = sorted({k for r in results for k in r.keys()})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"\nDetailed per-question results written to {out_path}")

    # Quantitative summary
    print("\n==================== SUMMARY METRICS ====================")
    summarize_metric("Accuracy (proxy)", [r["accuracy"] for r in results])
    summarize_metric("Faithfulness (proxy)", [r["faithfulness"] for r in results])
    summarize_metric("Retrieval precision", [r["retrieval_precision"] for r in results])
    summarize_metric("Retrieval recall (approx)", [r["retrieval_recall"] for r in results])
    summarize_metric("Hallucination flag", [r["hallucination_flag"] for r in results])
    print("=========================================================")
    print("\nUse eval_results.csv for qualitative retrieval & error analysis.")


if __name__ == "__main__":
    main()
