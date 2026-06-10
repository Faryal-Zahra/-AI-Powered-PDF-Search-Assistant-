import os
from typing import List, Dict, Tuple
from dotenv import load_dotenv

load_dotenv()


class QAEngine:
    """
    Retrieval-Augmented Generation engine.
    Uses Google Gemini (via LangChain) for QA.
    """

    def __init__(self):
        self.llm = self._init_llm()

    def _init_llm(self):
        google_key = os.getenv("GOOGLE_API_KEY")

        if google_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            print("Using Google Gemini (gemini-2.5-flash) for QA")

            return ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=google_key,
                temperature=0.2,
                max_output_tokens=1024
            )

        else:
            print("No GOOGLE_API_KEY — using fallback extractive mode")
            return None

    def answer(self, question: str, chunks: List[Dict]) -> Tuple[str, List[str]]:
        sources = list(set(c["source"] for c in chunks))

        # Fallback mode
        if not self.llm:
            return self._extractive_fallback(question, chunks), sources

        # Build context
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Document: {chunk['source']} | Page: {chunk.get('page', '?')}]\n{chunk['text']}"
            )

        context = "\n\n---\n\n".join(context_parts)

        # ✅ FIXED PROMPT (no source numbering hallucination)
        prompt = f"""
You are a precise research assistant.

Rules:
- Answer ONLY using the provided context.
- Do NOT use outside knowledge.
- Do NOT mention "source 1", "source 2", etc.
- Do NOT say "According to source...".
- If information is missing, say: "The document does not contain enough information."
- Keep answer clear, accurate, and concise.

Context:
{context}

Question:
{question}

Answer:
"""

        from langchain_core.messages import HumanMessage

        response = self.llm.invoke([
            HumanMessage(content=prompt)
        ])

        return response.content.strip(), sources

    def _extractive_fallback(self, question: str, chunks: List[Dict]) -> str:
        """Simple keyword-based fallback when no LLM is available."""

        q_words = set(question.lower().split())

        best_chunk = max(
            chunks,
            key=lambda c: sum(1 for w in q_words if w in c["text"].lower())
        )

        return (
            "[Fallback mode — set GOOGLE_API_KEY for AI answers]\n\n"
            f"Most relevant passage from '{best_chunk['source']}':\n\n"
            f"{best_chunk['text'][:600]}..."
        )