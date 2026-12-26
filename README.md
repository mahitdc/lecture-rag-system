# Lecture RAG System

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

An end-to-end **lecture audio assistant** that transcribes recorded lectures locally with **Faster-Whisper**, indexes them into a **FAISS** vector store, and routes questions to **Google Gemini** based on what you're actually asking for. Available as both a **Streamlit web app** and an **interactive CLI**.

<p align="center">
  <img src="assets/lecture-rag-demo.gif" alt="Lecture RAG System Pipeline" width="880"/>
</p>

## Why Not Just Use Naive RAG?

Standard "chunk → retrieve top-k → answer" RAG works fine for quick factual lookups, but it falls apart on real lecture recordings:
* If a student asks *"Summarize the whole lecture"* or *"Make flashcards from today's class"*, retrieving only 4–5 chunks misses 90% of the talk.
* If they ask *"Wait, what did you mean by that?"*, a blind vector search on *"that"* retrieves garbage.
* If they ask for a deeper conceptual explanation, you want the LLM to synthesize retrieved context rather than parrot a single sentence.

To solve this, **Lecture RAG System** adds an **intent classification layer** (`core/generator.py`) in front of retrieval so every query takes the right path.

---

## How the Pipeline Works

1. **Local Transcription (`core/transcriber.py`):**
   Uses `faster-whisper` (`WhisperModel`) to transcribe lecture audio into both a clean full-text transcript and segmented speech chunks—no external transcription API required.
2. **Semantic Chunking & Vector Indexing (`core/chunker.py`, `core/embeddings.py`, `core/retriever.py`):**
   Transcript segments are split with `RecursiveCharacterTextSplitter`, embedded using `GoogleGenerativeAIEmbeddings`, and saved locally in a per-lecture `faiss_<lecture_name>/` folder alongside `transcript.txt`. Once a lecture is processed, you can reload its FAISS index anytime without re-transcribing.
3. **4-Way Intent Routing (`rag_pipeline.py`):**
   Before hitting the vector store, `classify_intent()` inspects the query and recent chat history (`chat_history[-6:]`) and routes it to one of four handlers:
   * **`conversational`** — Handles greetings and follow-ups using recent conversation history (`handle_conversational`).
   * **`generative`** — Reads the full saved `transcript.txt` for tasks like summaries, study guides, or topic outlines (`generate_from_transcript`).
   * **`comprehension`** — Retrieves relevant FAISS chunks and walks through concepts step by step (`explain_with_context`).
   * **`factual`** — Retrieves top-matching chunks and answers specific questions grounded in what the lecturer actually said (`generate_answer`).

---

## Project Structure

```text
├── core/
│   ├── transcriber.py   # Local audio transcription via faster-whisper
│   ├── chunker.py       # Segment-aware text splitting
│   ├── embeddings.py    # Google Generative AI embedding wrapper
│   ├── retriever.py     # FAISS index creation and similarity search
│   └── generator.py     # Intent classifier & Gemini response handlers
├── ui/
│   └── app.py           # Streamlit web interface with file upload & chat history
├── main.py              # Interactive CLI (process new audio or chat with saved FAISS DBs)
├── rag_pipeline.py      # Orchestrates ingestion and intent-routed Q&A
└── requirements.txt     # Python dependencies
```

---

## Quickstart

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/mahitdc/lecture-rag-system.git
cd lecture-rag-system
pip install -r requirements.txt
```

### 2. Set Your Gemini API Key
Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Run the App

**Streamlit Web UI:**
```bash
streamlit run ui/app.py
```

**Interactive CLI:**
```bash
python main.py
```
From the CLI, choose **`1`** to transcribe and index a new lecture audio file, or **`2`** to chat with any previously indexed `faiss_*` database.

---

## Tech Stack
* **Speech-to-Text:** `faster-whisper`
* **RAG & Embeddings:** `langchain-community`, `langchain-text-splitters`, `langchain-google-genai`, `faiss-cpu`
* **LLM:** Google Gemini (`ChatGoogleGenerativeAI` & `GoogleGenerativeAIEmbeddings`)
* **Interfaces:** `streamlit` (Web UI) & Python CLI (`main.py`)
