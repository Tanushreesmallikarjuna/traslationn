"""Tests for Step 6 (RAG chunking, retrieval, and Q&A)."""
import pytest

from src.rag import RagError, answer_question, chunk_text, retrieve_chunks


def test_chunk_text_splits_long_document_with_overlap():
    text = " ".join(f"word{i}" for i in range(150))
    chunks = chunk_text(text, chunk_size=120, overlap=25)
    assert len(chunks) > 2
    assert all(len(c) <= 130 for c in chunks)


def test_retrieve_chunks_ranks_relevant_passage_first():
    chunks = [
        "The king built a stone temple near the river.",
        "Rain fell heavily on the mountain village yesterday.",
        "Students read old palm leaf manuscripts at school.",
    ]
    ranked = retrieve_chunks("Where did the king build the temple?", chunks, top_k=2)
    assert len(ranked) == 2
    assert "temple" in ranked[0][0].lower()
    assert ranked[0][1] >= ranked[1][1]


def test_answer_question_offline_fallback_returns_passages(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = answer_question(
        "What did the king build?",
        postprocessed_text="The king built a stone temple near the river.",
    )
    assert res.used_llm is False
    assert "temple" in res.answer.lower()
    assert len(res.retrieved_chunks) >= 1


def test_answer_question_rejects_empty_question_or_doc():
    with pytest.raises(RagError, match="enter a question"):
        answer_question("   ", "Some text")
    with pytest.raises(RagError, match="Translate a manuscript"):
        answer_question("What is this?", "   ")
