#!/usr/bin/env python3
"""
legal_lp_gen.py

Generation module for the LawPhil RA corpus (RAG over statutes).

- Uses LegalLPDenseRetriever or LegalLPHybridRetriever over the LawPhil RA index.
- Uses a local LLM via Ollama (qwen3:8b) for answer generation.
- Prompt template forces grounding on retrieved RA text and requires citations.
- Supports optional question-aware context filtering (sentence-level).
- Uses Ollama structured outputs (JSON schema) so answers are machine-parseable.

Run:
  uv run legal_lp_gen.py
"""

from typing import List, Dict, Any, Optional, Tuple
import json
import re

import ollama

from legal_lp_dense_retriever import LegalLPDenseRetriever

# Optional: hybrid retriever for RAG v2
try:
    from legal_lp_hybrid_retriever import LegalLPHybridRetriever
except ImportError:
    LegalLPHybridRetriever = None  # type: ignore

LLM_MODEL = "qwen3:8b"
LLM_HOST = "202.92.159.241:11434"


# -------------------
# Structured output schema
# -------------------

# The model will be forced to output JSON with this structure
ANSWER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "The final grounded answer to the user's legal question, in natural language.",
        },
        "citations": {
            "type": "array",
            "items": {
                "type": "string",
                "description": "Document IDs used in the reasoning (e.g., 'DOC1', 'DOC2').",
            },
            "description": "List of [DOCi] identifiers that support the answer.",
        },
        "confident": {
            "type": "boolean",
            "description": "Whether the answer is well-supported by the provided documents.",
        },
    },
    "required": ["answer"],
}


class LawPhilGenerator:
    """
    Generator module for questions about LawPhil RAs.

    Pipeline:
      1. Retrieve top-k RA chunks (dense or hybrid).
      2. Optionally apply question-aware sentence-level context filtering.
      3. Construct a grounded prompt with [DOC1], [DOC2], ...
      4. Call local LLM via Ollama (qwen3:8b) with structured JSON output.
      5. Return structured result: answer + citations + confidence + retrieved evidence.

    RAG variants:
      - RAG v1: dense retriever, no context filtering
          LawPhilGenerator(use_hybrid_retriever=False, use_context_filter=False)

      - RAG v2: hybrid retriever, question-aware context filtering
          LawPhilGenerator(use_hybrid_retriever=True, use_context_filter=True)
    """

    def __init__(
        self,
        retriever: Optional[Any] = None,
        llm_model: str = LLM_MODEL,
        llm_host: str = LLM_HOST,
        top_k: int = 5,
        use_hybrid_retriever: bool = False,
        use_context_filter: bool = False,
        max_sentences_total: int = 20,
    ) -> None:
        """
        Args:
            retriever: Optional custom retriever. If None, one is created based on
                       use_hybrid_retriever.
            llm_model: Ollama model name for generation.
            llm_host: Ollama host.
            top_k: Number of documents (nodes) to retrieve.
            use_hybrid_retriever: If True, use LegalLPHybridRetriever (BM25 + dense).
            use_context_filter: If True, apply question-aware sentence-level filtering
                                on retrieved nodes before sending context to LLM.
            max_sentences_total: Max total sentences to keep across all docs when
                                 use_context_filter=True.
        """
        self.top_k = top_k
        self.use_context_filter = use_context_filter
        self.max_sentences_total = max_sentences_total

        # Choose retriever
        if retriever is not None:
            self.retriever = retriever
        else:
            if use_hybrid_retriever and LegalLPHybridRetriever is not None:
                self.retriever = LegalLPHybridRetriever(default_k=top_k)
                print("[LawPhilGenerator] Using LegalLPHybridRetriever (hybrid).")
            else:
                # Fallback or RAG v1 baseline
                self.retriever = LegalLPDenseRetriever(default_k=top_k)
                print("[LawPhilGenerator] Using LegalLPDenseRetriever (dense-only).")

        self.llm_model = llm_model
        self.client = ollama.Client(llm_host)

        print(f"[LawPhilGenerator] use_context_filter={self.use_context_filter}, "
              f"max_sentences_total={self.max_sentences_total}")

    # -------------------
    # Tokenization & sentence helpers (for context filtering)
    # -------------------

    def _simple_tokenize(self, text: str) -> List[str]:
        """
        Simple tokenizer:
          - lowercase
          - remove non-alphanumeric chars
          - split on whitespace
        """
        text = text.lower()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        tokens = [t for t in text.split() if t]
        return tokens

    def _sentence_relevance(self, question: str, sentence: str) -> float:
        """
        Simple lexical overlap score between question and a sentence.
        Uses Jaccard overlap on token sets.
        """
        q_tokens = set(self._simple_tokenize(question))
        s_tokens = set(self._simple_tokenize(sentence))
        if not q_tokens or not s_tokens:
            return 0.0
        return len(q_tokens & s_tokens) / len(q_tokens | s_tokens)

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Naive sentence splitter for RA-style text:
          - normalize whitespace
          - split on punctuation that usually ends sentences (.!?)
        """
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []

        # Split on punctuation followed by whitespace
        sentences = re.split(r"(?<=[.!?])\s+", text)
        # Filter out extremely short fragments
        return [s.strip() for s in sentences if len(s.strip()) > 20]

    # -------------------
    # Context building
    # -------------------

    def _format_context(self, nodes) -> str:
        """
        Format retrieved nodes as numbered documents [DOC1], [DOC2], ...
        including URL and doc_index in the header for traceability.

        This is the original RAG v1 behavior (no filtering).
        """
        parts: List[str] = []
        for i, node in enumerate(nodes, 1):
            meta = node.metadata or {}
            url = meta.get("url", "")
            doc_index = meta.get("doc_index", "")
            header = f"[DOC{i}] url={url}, doc_index={doc_index}"
            body = node.text
            parts.append(f"{header}\n{body}")
        return "\n\n".join(parts)

    def _format_context_filtered(
        self,
        question: str,
        nodes,
    ) -> str:
        """
        Question-aware context filtering (for RAG v2):

          1. Split each node into sentences.
          2. Score each sentence vs the question using lexical overlap.
          3. Keep top `max_sentences_total` sentences across ALL nodes.
          4. Regroup them under [DOCi] headers.

        If no sentences pass or something goes wrong, falls back to _format_context.
        """
        scored_sentences: List[Tuple[float, int, str]] = []

        for i, node in enumerate(nodes, 1):
            sentences = self._split_into_sentences(node.text)
            for sent in sentences:
                score = self._sentence_relevance(question, sent)
                if score <= 0.0:
                    continue
                scored_sentences.append((score, i, sent))

        if not scored_sentences:
            # Fallback: use full context
            print("[LawPhilGenerator] No high-relevance sentences found; "
                  "falling back to full context.")
            return self._format_context(nodes)

        # Sort sentences by descending score and keep top N
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top = scored_sentences[: self.max_sentences_total]

        # Group sentences back per DOCi
        doc_to_sents: Dict[int, List[str]] = {}
        for score, doc_idx, sent in top:
            doc_to_sents.setdefault(doc_idx, []).append(sent)

        parts: List[str] = []
        for i, node in enumerate(nodes, 1):
            if i not in doc_to_sents:
                continue  # this doc had no top sentences

            meta = node.metadata or {}
            url = meta.get("url", "")
            doc_index = meta.get("doc_index", "")
            header = f"[DOC{i}] url={url}, doc_index={doc_index}"

            body = " ".join(doc_to_sents[i])
            parts.append(f"{header}\n{body}")

        if not parts:
            print("[LawPhilGenerator] Filtered context ended up empty; "
                  "falling back to full context.")
            return self._format_context(nodes)

        return "\n\n".join(parts)

    def _build_messages(self, question: str, context: str) -> List[Dict[str, str]]:
        """
        Build a grounded prompt that forces the model to rely only on retrieved RA text
        and cite specific documents as [DOC1], [DOC2], etc.

        The model is instructed to return JSON with keys:
          - answer: string
          - citations: list of strings like "DOC1", "DOC2"
          - confident: boolean
        """
        system_prompt = (
            "You are a careful legal assistant specializing in Philippine statutes "
            "from the LawPhil corpus.\n"
            "You MUST answer ONLY based on the retrieved Republic Acts provided.\n"
            "Do not invent laws, sections, or doctrines that are not clearly present in the text.\n"
            "When you use information from a document, cite it inline using [DOC1], [DOC2], etc.\n"
            "If the documents do not provide enough information to answer confidently, "
            "say so explicitly.\n"
        )

        user_prompt = f"""You are given a user question and several retrieved Republic Acts from LawPhil.

Question:
{question}

Retrieved documents (statutory text):
{context}

Instructions:
- Base your answer ONLY on the retrieved statutory text above.
- Do NOT rely on outside knowledge beyond what is in the documents.
- If a statement is supported by a specific document, cite it like [DOC1] or [DOC2].
- If the answer is not clearly supported by any document, your answer should say so.
- Your final response MUST be returned as a JSON object with the following fields:
  - "answer": string. A concise, well-structured answer (1–3 short paragraphs or bullet points).
  - "citations": array of strings, each one being a DOC identifier you used (e.g., "DOC1", "DOC3").
  - "confident": boolean, true if the answer is well-supported by the statutes, false otherwise.

Do NOT include any text outside of this JSON object."""
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    # -------------------
    # Public API
    # -------------------

    def generate_answer(self, question: str) -> Dict[str, Any]:
        """
        Full LawPhil RAG flow with structured JSON output:
          - retrieve evidence
          - optionally apply question-aware context filtering
          - build grounded prompt
          - call local LLM with JSON schema
          - parse and return structured result
        """
        # 1) Retrieve RA chunks
        nodes = self.retriever.retrieve(question, k=self.top_k)

        # 2) Build context: full or filtered
        if self.use_context_filter:
            context = self._format_context_filtered(question, nodes)
        else:
            context = self._format_context(nodes)

        # 3) Build messages
        messages = self._build_messages(question, context)

        # 4) Call LLM via Ollama with structured output
        response = self.client.chat(
            model=self.llm_model,
            messages=messages,
            format=ANSWER_SCHEMA,        # 🔐 enforce JSON schema
            options={"temperature": 0},  # more deterministic for legal answers
        )

        raw_content = response["message"]["content"]

        # 5) Parse structured JSON output (with fallback)
        answer_text: str
        citations: List[str]
        confident: Optional[bool]

        parsed: Optional[Dict[str, Any]] = None
        try:
            parsed = json.loads(raw_content)
            answer_text = str(parsed.get("answer", "")).strip()
            citations = parsed.get("citations", []) or []
            citations = [str(c).strip() for c in citations]
            confident_val = parsed.get("confident", None)
            confident = bool(confident_val) if isinstance(confident_val, bool) else None
        except Exception as e:
            print("[WARN] Failed to parse structured output, falling back to raw text:", e)
            answer_text = raw_content.strip()
            citations = []
            confident = None

        return {
            "question": question,
            "answer": answer_text,   # clean text answer
            "citations": citations,  # ["DOC1", "DOC3", ...]
            "confident": confident,  # True/False/None
            "nodes": nodes,          # retrieval evidence
            "raw_response": response,
            "raw_parsed": parsed,    # original JSON dict (or None on failure)
        }


# -------------------
# Demo main()
# -------------------

def main():
    # RAG v2 demo: hybrid + context filtering (if hybrid retriever is available)
    generator = LawPhilGenerator(
        top_k=5,
        use_hybrid_retriever=True,
        use_context_filter=True,
        max_sentences_total=20,
    )

    question = "Where does it say that Civil service eligibility shall be permanent and shall have no time limit?"
    result = generator.generate_answer(question)

    print("\n=== QUESTION ===")
    print(result["question"])

    print("\n=== ANSWER (STRUCTURED) ===")
    print("Answer text:\n", result["answer"])
    print("\nCitations:", result["citations"])
    print("Confident:", result["confident"])

    print("\n=== RETRIEVED DOCUMENTS ===")
    for i, node in enumerate(result["nodes"], 1):
        print(f"\n---- DOC{i} ----")
        print(node.text[:800])  # truncate for readability
        print("\n[Metadata]", node.metadata)


if __name__ == "__main__":
    main()
