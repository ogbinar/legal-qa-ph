#!/usr/bin/env python3
"""
Observable RAG QA over the Philippine Constitution using:

- Chroma (persistent vector DB)
- nomic-embed-text:v1.5 for embeddings via Ollama
- gemma3:1b as the main LLM via Ollama

This version logs:
- The user query
- Retrieved context (per chunk: article/section + snippet)
- The final LLM answer
"""

from typing import List, Dict, Any
import textwrap

import ollama
import chromadb


DB_PATH = "phil_const_chroma_ollama"
COLLECTION_NAME = "philippine_constitution"
EMBED_MODEL = "nomic-embed-text:v1.5"
LLM_MODEL = "gemma3:1b"

# Toggle this to False if you want less noise
VERBOSE = True
SHOW_FULL_CONTEXT = False      # if True, prints full chunks; else, just snippets
SNIPPET_CHARS = 300            # length of snippet shown in logs


# =========================
# 1. Load Chroma collection
# =========================

def load_collection(
    db_path: str = DB_PATH,
    collection_name: str = COLLECTION_NAME,
):
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(name=collection_name)
    return collection


# =========================
# 2. Retrieve context
# =========================

def embed_query(query: str, model_name: str = EMBED_MODEL) -> List[float]:
    """Get embedding for a query using Ollama."""
    if VERBOSE:
        print(f"[EMBED] Using {model_name} to embed query...")
    resp = ollama.embeddings(model=model_name, prompt=query)
    return resp["embedding"]


def retrieve_context(
    collection,
    query: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Return top_k chunks (text + metadata) from Chroma for a query."""
    q_emb = embed_query(query)

    if VERBOSE:
        print(f"[RETRIEVE] Querying Chroma for top {top_k} results...")

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context_chunks = []
    for doc, meta in zip(docs, metas):
        context_chunks.append({
            "text": doc,
            "metadata": meta,
        })

    if VERBOSE:
        print("\n==================== RETRIEVED CONTEXT ====================")
        for idx, ch in enumerate(context_chunks, start=1):
            md = ch["metadata"] or {}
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

            header = " | ".join(header_parts) if header_parts else f"Chunk {idx}"

            print(f"\n[CONTEXT #{idx}] {header}")
            if SHOW_FULL_CONTEXT:
                print(ch["text"])
            else:
                print(ch["text"][:SNIPPET_CHARS] + ("..." if len(ch["text"]) > SNIPPET_CHARS else ""))
        print("===========================================================\n")

    return context_chunks


# =========================
# 3. Build prompt for LLM
# =========================

def format_context(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a readable context block."""
    formatted = []
    for i, ch in enumerate(chunks, start=1):
        md = ch["metadata"] or {}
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

        header = " | ".join(header_parts) if header_parts else f"Chunk {i}"

        formatted.append(
            f"### Source {i}: {header}\n{ch['text']}"
        )

    return "\n\n".join(formatted)


def build_rag_prompt(user_query: str, context_chunks: List[Dict[str, Any]]) -> str:
    context_block = format_context(context_chunks)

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
{user_query}

--------------------
ANSWER:"""
    if VERBOSE:
        print("==================== LLM PROMPT (TRUNCATED) ====================")
        print(prompt[:1200] + ("..." if len(prompt) > 1200 else ""))
        print("===============================================================\n")
    return prompt


# =========================
# 4. Call Gemma via Ollama
# =========================

def call_llm(prompt: str, model_name: str = LLM_MODEL) -> str:
    if VERBOSE:
        print(f"[LLM] Calling {model_name} via Ollama...\n")
    resp = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a precise legal assistant for the Philippine Constitution."},
            {"role": "user", "content": prompt},
        ],
    )
    answer = resp["message"]["content"]
    if VERBOSE:
        print("==================== RAW LLM ANSWER ====================")
        print(answer)
        print("========================================================\n")
    return answer


# =========================
# 5. Main RAG pipeline
# =========================

def answer_question(
    query: str,
    collection,
    top_k: int = 5,
) -> str:
    if VERBOSE:
        print("\n==================== NEW QUERY ====================")
        print(f"USER QUERY: {query}")
        print("==================================================\n")

    chunks = retrieve_context(collection, query, top_k=top_k)
    if not chunks:
        msg = "I couldn’t retrieve any relevant context from the vector database."
        if VERBOSE:
            print("[WARN] " + msg)
        return msg

    prompt = build_rag_prompt(query, chunks)
    answer = call_llm(prompt)
    return answer


# =========================
# 6. Simple CLI loop
# =========================

def main():
    print("Loading Chroma collection...")
    collection = load_collection()
    print("Ready. Ask about the Philippine Constitution.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("Q> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        print("\n[PIPELINE] Running RAG flow...\n")
        answer = answer_question(query, collection, top_k=5)

        # Final, user-facing answer
        print("============== FINAL ANSWER (TO USER) ==============")
        print(answer)
        print("====================================================\n")


if __name__ == "__main__":
    main()
