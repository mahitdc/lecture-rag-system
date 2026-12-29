import sys
import types
from unittest.mock import MagicMock


def _install_stub_modules():
    """Stub heavy optional dependencies so rag_pipeline routing can be unit-tested offline."""
    if "faster_whisper" not in sys.modules:
        fw = types.ModuleType("faster_whisper")
        fw.WhisperModel = MagicMock()
        sys.modules["faster_whisper"] = fw

    if "dotenv" not in sys.modules:
        de = types.ModuleType("dotenv")
        de.load_dotenv = MagicMock()
        sys.modules["dotenv"] = de

    if "langchain_google_genai" not in sys.modules:
        lgg = types.ModuleType("langchain_google_genai")
        lgg.GoogleGenerativeAIEmbeddings = MagicMock()
        lgg.ChatGoogleGenerativeAI = MagicMock()
        sys.modules["langchain_google_genai"] = lgg

    if "langchain_community.vectorstores" not in sys.modules:
        lc = sys.modules.setdefault("langchain_community", types.ModuleType("langchain_community"))
        vs = types.ModuleType("langchain_community.vectorstores")
        vs.FAISS = MagicMock()
        vsu = types.ModuleType("langchain_community.vectorstores.utils")
        vsu.DistanceStrategy = MagicMock()
        sys.modules["langchain_community.vectorstores"] = vs
        sys.modules["langchain_community.vectorstores.utils"] = vsu
        lc.vectorstores = vs


_install_stub_modules()
import rag_pipeline  # noqa: E402


def test_handle_query_conversational(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "classify_intent", lambda q, h: "conversational")
    monkeypatch.setattr(
        rag_pipeline, "handle_conversational", lambda q, h: f"conv:{q}:{len(h) > 0}"
    )
    history = [{"role": "user", "content": "hi"}]
    res = rag_pipeline.handle_query("thanks!", "faiss_demo", chat_history=history)
    assert res == "conv:thanks!:True"


def test_handle_query_generative_missing_and_present(monkeypatch, tmp_path):
    monkeypatch.setattr(rag_pipeline, "classify_intent", lambda q, h: "generative")
    monkeypatch.setattr(
        rag_pipeline, "generate_from_transcript", lambda q, t: f"summary:{t}"
    )

    missing = rag_pipeline.handle_query("summarize", str(tmp_path / "missing"))
    assert "Transcript not found" in missing

    db_dir = tmp_path / "faiss_lec"
    db_dir.mkdir()
    (db_dir / "transcript.txt").write_text("Transformers use self-attention.", encoding="utf-8")
    present = rag_pipeline.handle_query("summarize", str(db_dir))
    assert present == "summary:Transformers use self-attention."


def test_handle_query_comprehension(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "classify_intent", lambda q, h: "comprehension")
    monkeypatch.setattr(rag_pipeline, "explain_with_context", lambda q, c: f"explain:{c}")

    monkeypatch.setattr(rag_pipeline, "get_relevant_chunks", lambda q, folder_name: "   ")
    assert "couldn't find relevant content" in rag_pipeline.handle_query("why?", "faiss_lec")

    monkeypatch.setattr(rag_pipeline, "get_relevant_chunks", lambda q, folder_name: "attention weights")
    assert rag_pipeline.handle_query("why?", "faiss_lec") == "explain:attention weights"


def test_handle_query_factual(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "classify_intent", lambda q, h: "factual")
    monkeypatch.setattr(rag_pipeline, "generate_answer", lambda q, c: f"ans:{c}")

    monkeypatch.setattr(rag_pipeline, "get_relevant_chunks", lambda q, folder_name: "")
    assert "couldn't find that specific information" in rag_pipeline.handle_query("when?", "faiss_lec")

    monkeypatch.setattr(rag_pipeline, "get_relevant_chunks", lambda q, folder_name: "1997")
    assert rag_pipeline.handle_query("when?", "faiss_lec") == "ans:1997"
