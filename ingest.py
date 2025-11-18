#!/usr/bin/env python3
"""
Ingest Philippine Constitution (sample-data.txt) into a Chroma vector DB
using Ollama + nomic-embed-text:v1.5 for embeddings.
"""

import re
from pathlib import Path
from typing import List, Dict, Any

import ollama
import chromadb
from chromadb.config import Settings


# =========================
# 1. Load & clean text
# =========================



def load_and_clean_text(path: str) -> str:
    """Load raw text from file and do light normalization."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")

    # Normalize newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Compress 3+ blank lines to just 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Normalize extra spaces / tabs
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# =========================
# 2. Chunking with metadata
# =========================

ARTICLE_RE = re.compile(r"^\s*ARTICLE\s+([IVXLC]+)\b(.*)$", re.IGNORECASE)
SECTION_RE = re.compile(r"^\s*(?:Section|Sec\.)\s+(\d+)\.?\s*(.*)$", re.IGNORECASE)
PREAMBLE_RE = re.compile(r"^\s*PREAMBLE\b", re.IGNORECASE)


def chunk_constitution(
    text: str,
    max_chars: int = 800,
) -> List[Dict[str, Any]]:
    """
    Scan line-by-line, track current ARTICLE / SECTION, and create chunks
    with metadata. Each chunk is roughly <= max_chars characters.
    """
    lines = text.split("\n")

    current_article = None
    current_article_title = None
    current_section = None
    current_section_title = None

    buffer: List[str] = []
    chunks: List[Dict[str, Any]] = []

    def flush_buffer():
        nonlocal buffer, chunks
        if not buffer:
            return

        chunk_text = " ".join(buffer).strip()
        if not chunk_text:
            buffer = []
            return

        metadata = {
            "article": current_article,              # e.g., "III"
            "article_title": current_article_title,  # e.g., "BILL OF RIGHTS"
            "section": current_section,              # e.g., 1
            "section_title": current_section_title,  # e.g., "Due process"
            "char_len": len(chunk_text),
            "source": "sample-data.txt",
            "document": "1987_Constitution_of_the_Republic_of_the_Philippines",
            "language": "fil-en",  # Filipino/English mix
        }

        chunks.append({
            "text": chunk_text,
            "metadata": metadata,
        })
        buffer = []

    for raw_line in lines:
        line = raw_line.strip()

        # Blank line => paragraph break: flush current buffer as a chunk
        if not line:
            flush_buffer()
            continue

        # Detect PREAMBLE
        if PREAMBLE_RE.match(line):
            flush_buffer()
            current_article = "PREAMBLE"
            current_article_title = None
            current_section = None
            current_section_title = None
            # We don't add the word "PREAMBLE" alone; content lines follow.
            continue

        # Detect ARTICLE
        m_article = ARTICLE_RE.match(line)
        if m_article:
            flush_buffer()
            roman, rest = m_article.groups()
            current_article = roman.upper()
            current_article_title = rest.strip(" -–—") or None
            current_section = None
            current_section_title = None
            continue

        # Detect SECTION
        m_section = SECTION_RE.match(line)
        if m_section:
            # New section; flush previous buffer so we start clean
            flush_buffer()
            sec_num, rest = m_section.groups()
            current_section = int(sec_num)
            current_section_title = rest.strip(" -–—") or None

            # Include the section heading as part of the text
            buffer.append(raw_line.strip())
        else:
            # Just a normal content line
            buffer.append(raw_line.strip())

        # If chunk is too long, flush it
        current_len = sum(len(p) + 1 for p in buffer)
        if current_len >= max_chars:
            flush_buffer()

    # Final flush after loop
    flush_buffer()

    return chunks


# =====================================
# 3. Metadata normalization for Chroma
# =====================================

def normalize_metadata(md: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chroma's Rust backend does NOT support None values in metadata.
    This strips keys with None values.
    (You can change this to map None -> "" if you prefer.)
    """
    cleaned: Dict[str, Any] = {}
    for k, v in md.items():
        if v is None:
            continue  # drop keys where the value is None
        cleaned[k] = v
    return cleaned


# =====================================
# 4. Embeddings via Ollama (nomic-embed)
# =====================================

def embed_batch_ollama(
    texts: List[str],
    model_name: str = "nomic-embed-text:v1.5",
) -> List[list]:
    """
    Generate embeddings for a batch of texts using Ollama.
    """
    embeddings: List[list] = []
    total = len(texts)
    for i, t in enumerate(texts, start=1):
        print(f"Embedding {i}/{total}...", end="\r")
        
        resp = ollama_client.embeddings(model=model_name, prompt=t)
        embeddings.append(resp["embedding"])
    print()  # newline after progress
    return embeddings


# =========================
# 5. Build Chroma DB
# =========================

def build_vector_db(
    chunks: List[Dict[str, Any]],
    db_path: str = "phil_const_chroma_ollama",
    collection_name: str = "philippine_constitution",
    model_name: str = "nomic-embed-text:v1.5",
):
    """
    Build a persistent Chroma collection from the provided chunks
    using embeddings from Ollama.
    """
    print(f"Creating Chroma DB at: {db_path}")
    client = chromadb.PersistentClient(path=db_path)

    # We won't pass an embedding function because we provide embeddings manually
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    metadatas = [normalize_metadata(c["metadata"]) for c in chunks]
    ids = [f"chunk-{i}" for i in range(len(chunks))]

    print(f"Embedding {len(texts)} chunks with Ollama ({model_name})...")
    embeddings = embed_batch_ollama(texts, model_name=model_name)

    print("Adding to Chroma collection...")
    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    print("Done building vector DB.")
    return client, collection


# =========================
# 6. Example semantic query
# =========================

def example_query(
    collection,
    query: str,
    model_name: str = "nomic-embed-text:v1.5",
    top_k: int = 5,
):
    """
    Run a simple similarity search by embedding the query with Ollama
    and querying the Chroma collection.
    """
    print(f"\nQuery: {query}")
    q_emb = ollama_client.embeddings(model=model_name, prompt=query)["embedding"]

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    for i in range(len(docs)):
        print(f"\nResult #{i+1}")
        print("-" * 60)
        print("Text:")
        print(docs[i][:500], "...")
        print("\nMetadata:")
        print(metas[i])


# =========================
# 7. Main entrypoint
# =========================

if __name__ == "__main__":
    INPUT_PATH = "sample-data.txt"
    DB_PATH = "phil_const_chroma_ollama"
    COLLECTION_NAME = "philippine_constitution"
    EMBED_MODEL = "nomic-embed-text:v1.5"
    
    ollama_client = ollama.Client('202.92.159.241:11434')
    ollama_client.pull(EMBED_MODEL)

    print(f"Loading: {INPUT_PATH}")
    raw_text = load_and_clean_text(INPUT_PATH)

    print("Chunking with metadata...")
    chunks = chunk_constitution(raw_text, max_chars=800)
    print(f"Created {len(chunks)} chunks.")

    client, collection = build_vector_db(
        chunks,
        db_path=DB_PATH,
        collection_name=COLLECTION_NAME,
        model_name=EMBED_MODEL,
    )

    # Quick sanity check query
    example_query(
        collection,
        "What does the Bill of Rights say in Article III, Section 1?",
        model_name=EMBED_MODEL,
        top_k=3,
    )
