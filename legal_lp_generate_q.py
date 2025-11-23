#!/usr/bin/env python3
"""
legal_lp_qa_gen_serial.py

Serial Q&A generation module for the LawPhil RA corpus (RAG over statutes).

- Uses LegalLPDenseRetriever (dense retriever over LawPhil RA index).
- Uses a local LLM via Ollama (qwen3:8b) for Q&A generation.
- From each retrieved RA chunk ("document"), selects concrete facts
  (person, event, object, place, reason) and generates Q&A pairs.
- Uses structured Ollama JSON output so Q&A pairs are machine-parseable.
- Generates Q&A in SERIAL: one LLM call per node (or per small context),
  accumulating until a global max (e.g., 100) is reached.
- Saves Q&A pairs to a JSONL file.

Run:
  uv run legal_lp_qa_gen_serial.py
"""

from typing import List, Dict, Any, Optional, Set
import json
import ollama

from legal_lp_dense_retriever import LegalLPDenseRetriever

LLM_MODEL = "qwen3:8b"
LLM_HOST = "202.92.159.241:11434"


# -------------------
# Structured output schema for per-call Q&A generation
# -------------------

QA_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "qa_pairs": {
            "type": "array",
            "description": (
                "A list of grounded Q&A pairs derived strictly from the provided statutes."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A clear question about a specific fact (object, event, person, place, reason) from the statutes."
                    },
                    "answer": {
                        "type": "string",
                        "description": "A concise answer grounded ONLY in the statutory text, with inline [DOCi] citation(s)."
                    },
                    "citations": {
                        "type": "array",
                        "description": "List of [DOCi] identifiers that directly support the answer.",
                        "items": {
                            "type": "string"
                        }
                    },
                    "fact_type": {
                        "type": "string",
                        "description": "What kind of fact the question is about.",
                        "enum": ["person", "event", "object", "place", "reason", "other"]
                    }
                },
                "required": ["question", "answer"]
            }
        }
    },
    "required": ["qa_pairs"],
}


class LawPhilQAGeneratorSerial:
    """
    Q&A generator module for LawPhil RAs with SERIAL generation.

    Pipeline:
      1. Retrieve top-k RA chunks (nodes).
      2. For each node (one-by-one):
         a. Format it as [DOC1] context.
         b. Ask the LLM (Ollama) to extract a few facts (person/event/object/place/reason)
            and turn them into Q&A pairs (structured JSON).
      3. Accumulate Q&A pairs across nodes until a global max is reached.
      4. Optionally write Q&A pairs to JSONL.
    """

    def __init__(
        self,
        retriever: Optional[LegalLPDenseRetriever] = None,
        llm_model: str = LLM_MODEL,
        llm_host: str = LLM_HOST,
        top_k: int = 50,              # how many nodes to pull for generation
        max_pairs_per_node: int = 5,  # how many QAs per node per call
    ) -> None:
        self.retriever = retriever or LegalLPDenseRetriever(default_k=top_k)
        self.top_k = top_k

        self.llm_model = llm_model
        self.client = ollama.Client(llm_host)

        self.max_pairs_per_node = max_pairs_per_node

    # -------------------
    # Helpers
    # -------------------

    def _format_single_node_as_doc1(self, node) -> str:
        """
        Format a single node as [DOC1] with metadata for traceability.
        """
        meta = node.metadata or {}
        url = meta.get("url", "")
        doc_index = meta.get("doc_index", "")
        header = f"[DOC1] url={url}, doc_index={doc_index}"
        body = node.text
        return f"{header}\n{body}"

    def _build_messages_for_node(
        self,
        seed_instruction: str,
        node_context: str,
        max_pairs_for_node: int,
    ) -> List[Dict[str, str]]:
        """
        Build grounded messages for a SINGLE node:
          - The node is presented as DOC1.
          - Ask for up to `max_pairs_for_node` Q&A pairs.
        """
        system_prompt = (
            "You are a careful legal assistant specializing in Philippine statutes "
            "from the LawPhil corpus.\n"
            "You MUST rely ONLY on the provided statutory text from the retrieved "
            "Republic Act (DOC1).\n"
            "Do not invent laws, sections, or doctrines that are not present in the text.\n"
            "Each Q&A pair must be grounded in a clear fact from DOC1 and "
            "include inline [DOC1] citation(s) in the answer.\n"
        )

        user_prompt = f"""You are given one retrieved Republic Act chunk from LawPhil, labeled [DOC1].

Your task:
1. Carefully read [DOC1].
2. Identify concrete, explicit facts of the following types:
   - person: a named person or group/organization given a role or power
   - event: something that happens or is authorized to happen (e.g., campaign, creation of a body)
   - object: a thing or asset (e.g., land, fund, building, benefits)
   - place: a specific geographic location (e.g., within the City of Manila)
   - reason: an explicit purpose, justification, or policy stated in the law
3. For each fact, generate ONE Q&A pair:
   - The question should directly ask about that fact.
   - The answer should be concise, accurate, and grounded ONLY on [DOC1].
   - The answer MUST cite [DOC1] in the answer text.
   - Label each Q&A with a "fact_type" indicating which category the fact belongs to.

Seed instruction / theme:
{seed_instruction}

Retrieved statute chunk:
{node_context}

Output requirements:
- Generate at most {max_pairs_for_node} Q&A pairs for this single chunk.
- Only generate Q&A pairs that are clearly supported by [DOC1].
- Your entire response MUST be a single JSON object with this shape:
  {{
    "qa_pairs": [
      {{
        "question": "...",
        "answer": "... (with [DOC1] citation)",
        "citations": ["DOC1"],
        "fact_type": "person" | "event" | "object" | "place" | "reason" | "other"
      }},
      ...
    ]
  }}

Do NOT include any text outside of this JSON object."""
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _call_llm_for_node(
        self,
        messages: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """
        Call Ollama with structured JSON output for a single node.
        """
        response = self.client.chat(
            model=self.llm_model,
            messages=messages,
            format=QA_SCHEMA,           # enforce schema
            options={"temperature": 0}, # deterministic-ish
        )
        return response

    @staticmethod
    def _parse_qa_pairs_from_response(
        response: Dict[str, Any],
        max_pairs: int,
        seen_questions: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Parse the structured JSON response from the LLM,
        normalize the Q&A pairs, enforce max_pairs and deduplicate on question.
        """
        raw_content = response["message"]["content"]
        qa_pairs: List[Dict[str, Any]] = []
        parsed: Optional[Dict[str, Any]] = None

        try:
            parsed = json.loads(raw_content)
            qa_list = parsed.get("qa_pairs", []) or []

            normalized_pairs: List[Dict[str, Any]] = []
            for item in qa_list:
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if not q or not a:
                    continue

                # Simple dedup on question text, if tracking across nodes
                if seen_questions is not None and q in seen_questions:
                    continue

                citations_raw = item.get("citations", []) or []
                citations = [str(c).strip() for c in citations_raw if str(c).strip()]
                fact_type = str(item.get("fact_type", "other") or "other").strip().lower()

                normalized_pairs.append(
                    {
                        "question": q,
                        "answer": a,
                        "citations": citations or ["DOC1"],
                        "fact_type": fact_type,
                    }
                )

            qa_pairs = normalized_pairs[:max_pairs]

        except Exception as e:
            print("[WARN] Failed to parse structured Q&A output:", e)
            qa_pairs = []

        return qa_pairs

    @staticmethod
    def save_qa_pairs_to_jsonl(qa_pairs: List[Dict[str, Any]], path: str) -> None:
        """
        Save Q&A pairs to a JSONL file, one object per line.
        """
        with open(path, "w", encoding="utf-8") as f:
            for item in qa_pairs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # -------------------
    # Public SERIAL API
    # -------------------

    def generate_qa_pairs_serial(
        self,
        seed_question: str,
        max_pairs: int = 100,
        out_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Serial Q&A generation:

        - Retrieve `top_k` nodes using the seed_question.
        - For each node, call the LLM to generate up to `max_pairs_per_node` Q&A pairs.
        - Accumulate Q&A pairs across nodes until `max_pairs` is reached.
        - Optionally write final Q&A pairs to JSONL at `out_path`.

        Returns:
            {
              "seed_question": str,
              "qa_pairs": List[Dict[str, Any]],
              "nodes": List[Node],      # the nodes we iterated over
            }
        """
        # 1) Retrieve nodes
        nodes = self.retriever.retrieve(seed_question, k=self.top_k)

        all_pairs: List[Dict[str, Any]] = []
        seen_questions: Set[str] = set()

        for idx, node in enumerate(nodes, 1):
            if len(all_pairs) >= max_pairs:
                break

            print(f"[INFO] Processing node {idx}/{len(nodes)}")

            # Node-level metadata for gold fields
            meta = node.metadata or {}
            gold_url = meta.get("url", "")
            gold_doc_index = meta.get("doc_index", None)

            # 2) Format node as [DOC1] context
            context = self._format_single_node_as_doc1(node)

            # 3) Build messages for this node
            messages = self._build_messages_for_node(
                seed_instruction=seed_question,
                node_context=context,
                max_pairs_for_node=self.max_pairs_per_node,
            )

            # 4) Call LLM
            response = self._call_llm_for_node(messages)

            # 5) Parse and normalize Q&A pairs
            remaining = max_pairs - len(all_pairs)
            new_pairs = self._parse_qa_pairs_from_response(
                response,
                max_pairs=min(self.max_pairs_per_node, remaining),
                seen_questions=seen_questions,
            )

            # 6) Update seen questions / global list, and attach gold_* metadata
            for qa in new_pairs:
                qa["gold_url"] = gold_url
                qa["gold_doc_index"] = gold_doc_index
                qa["gold_source"] = "lawphil_ra"
                qa["gold_node_id"] = getattr(node, "node_id", None)

                seen_questions.add(qa["question"])
                all_pairs.append(qa)

            print(f"[INFO] Accumulated {len(all_pairs)} / {max_pairs} Q&A pairs.")

        # 7) Optional save
        if out_path is not None:
            self.save_qa_pairs_to_jsonl(all_pairs, out_path)
            print(f"[INFO] Saved {len(all_pairs)} Q&A pairs to {out_path}")

        return {
            "seed_question": seed_question,
            "qa_pairs": all_pairs,
            "nodes": nodes,
        }


# -------------------
# Demo main()
# -------------------

def main():
    generator = LawPhilQAGeneratorSerial(
        top_k=50,              # how many nodes to sweep
        max_pairs_per_node=5,  # per-node small batch
    )

    # Seed question just guides retrieval; content itself is not turned into Q&A.
    seed_question = "Generate factual questions about these Republic Acts."

    result = generator.generate_qa_pairs_serial(
        seed_question=seed_question,
        max_pairs=100,
        out_path="/projects/ai297-pa2/data/qa/lawphil_qa_pairs_serial.jsonl",
    )

    qa_pairs = result["qa_pairs"]
    print(f"\n[DONE] Total Q&A pairs generated: {len(qa_pairs)}")

    # Show a small sample
    for i, qa in enumerate(qa_pairs[:5], 1):
        print(f"\n=== QA {i} ===")
        print("Q:", qa["question"])
        print("A:", qa["answer"])
        print("Citations:", qa["citations"])
        print("Fact type:", qa["fact_type"])
        print("Gold URL:", qa.get("gold_url"))
        print("Gold doc_index:", qa.get("gold_doc_index"))


if __name__ == "__main__":
    main()
