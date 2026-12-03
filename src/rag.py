"""Step 6 - RAG Q&A over the translated & postprocessed manuscript.

Pipeline:
  1. chunk_text()       : split the postprocessed English text into overlapping chunks
  2. retrieve_chunks()  : rank chunks by TF-IDF cosine similarity to the user's question
  3. answer_question()  : pass retrieved chunks + conversation history to the LLM
                          (or return the best matching passages if offline / no API key)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import config  # noqa: F401  (loads .env)


class RagError(Exception):
    """Raised when a Q&A request cannot be processed."""


@dataclass
class RagAnswer:
    answer: str
    retrieved_chunks: list[tuple[str, float]] = field(default_factory=list)
    used_llm: bool = False


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
    """Split text into overlapping character-bounded chunks on word boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    words = cleaned.split()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        add_len = len(word) + (1 if current else 0)
        if current and current_len + add_len > chunk_size:
            chunk = " ".join(current)
            chunks.append(chunk)
            # Keep trailing words up to `overlap` characters for context continuity
            kept: list[str] = []
            kept_len = 0
            for prev in reversed(current):
                extra = len(prev) + (1 if kept else 0)
                if kept_len + extra > overlap:
                    break
                kept.insert(0, prev)
                kept_len += extra
            current = kept
            current_len = kept_len
        current.append(word)
        current_len += len(word) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


def retrieve_chunks(
    query: str,
    chunks: list[str],
    top_k: int = 4,
) -> list[tuple[str, float]]:
    """Return up to `top_k` (chunk, score) pairs ranked by TF-IDF cosine similarity."""
    if not chunks or not (query or "").strip():
        return []
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform(chunks + [query])
    except ValueError:
        # Fallback to character n-grams if all tokens were stop-words
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        matrix = vectorizer.fit_transform(chunks + [query])

    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked_idx = sims.argsort()[::-1][:top_k]
    return [(chunks[i], float(sims[i])) for i in ranked_idx]


def answer_question(
    question: str,
    postprocessed_text: str,
    ocr_text: str = "",
    source_lang: str = "",
    chat_history: list[dict] | None = None,
    top_k: int = 4,
) -> RagAnswer:
    """Answer a question grounded in the translated & postprocessed manuscript."""
    q = (question or "").strip()
    if not q:
        raise RagError("Please enter a question.")
    doc = (postprocessed_text or "").strip()
    if not doc:
        raise RagError("Translate a manuscript first before asking questions.")

    chunks = chunk_text(doc)
    retrieved = retrieve_chunks(q, chunks, top_k=top_k)
    # If all scores are 0 (e.g. broad summary question like "what is this about?"),
    # include the leading chunks so the assistant still sees the document.
    if not retrieved or all(score == 0.0 for _, score in retrieved):
        retrieved = [(c, 0.0) for c in chunks[:top_k]]

    context_block = "\n\n".join(
        f"[Excerpt {i + 1}]\n{chunk}" for i, (chunk, _) in enumerate(retrieved)
    )

    history_lines: list[str] = []
    for msg in (chat_history or [])[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role}: {msg.get('content', '')}")
    history_block = "\n".join(history_lines)

    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        passages = "\n\n".join(f"- {chunk}" for chunk, _ in retrieved)
        return RagAnswer(
            answer=f"Relevant passages from the translated manuscript:\n\n{passages}",
            retrieved_chunks=retrieved,
            used_llm=False,
        )

    try:
        from google import genai
        from google.genai import types
    except Exception:
        passages = "\n\n".join(f"- {chunk}" for chunk, _ in retrieved)
        return RagAnswer(
            answer=f"Relevant passages from the translated manuscript:\n\n{passages}",
            retrieved_chunks=retrieved,
            used_llm=False,
        )

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt = (
        "You are a helpful manuscript research assistant. Answer the user's question using the "
        "retrieved excerpts from the translated & postprocessed manuscript below.\n"
        "- For questions about what the document says, base your answer strictly on the excerpts.\n"
        "- If the user asks for related historical, cultural, or linguistic context, clearly "
        "distinguish what comes from the manuscript vs. general background knowledge.\n"
        "- If the answer is not in the manuscript and cannot be inferred from it, state that clearly.\n\n"
        f"Source language: {source_lang or 'Unknown'}\n\n"
        f"Retrieved manuscript excerpts:\n{context_block}\n\n"
        + (f"Original OCR text (for reference):\n{ocr_text[:1000]}\n\n" if ocr_text else "")
        + (f"Recent conversation:\n{history_block}\n\n" if history_block else "")
        + f"User question: {q}"
    )

    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        text = (response.text or "").strip()
        if not text:
            raise RagError("The assistant returned an empty response.")
        return RagAnswer(answer=text, retrieved_chunks=retrieved, used_llm=True)
    except RagError:
        raise
    except Exception as exc:
        raise RagError(f"Q&A failed: {exc}") from exc
