# 🔍 AI PDF Search Assistant

A Streamlit app that lets you upload PDFs, index them with FAISS vector search,
and ask natural-language questions — answered by Google Gemini AI.

## 🏗️ Tech Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| PDF Loading | LangChain `PyPDFLoader` |
| Text Splitting | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | Google Gemini `text-embedding-004` (or HuggingFace fallback) |
| Vector Search | FAISS (Facebook AI Similarity Search) |
| LLM / QA | Google Gemini `gemini-1.5-flash` via LangChain |

## ⚡ Quick Start

### 1. Clone / copy the project folder

```bash
cd pdf_search_assistant
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First run downloads the HuggingFace fallback model (~90 MB). If you set a Google API key, this is skipped.

### 4. Set up your API key

```bash
# Copy the template
cp .env.example .env

# Open .env and paste your key:
# GOOGLE_API_KEY=AIza...your_key_here
```

Get a free key at 👉 https://aistudio.google.com/app/apikey

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 📁 Project Structure

```
pdf_search_assistant/
├── app.py                  # Streamlit UI — main entry point
├── document_processor.py   # PDF loading + text chunking (LangChain)
├── vector_store.py         # FAISS index — embed + store + search
├── qa_engine.py            # RAG pipeline — Gemini LLM answer generation
├── requirements.txt        # Python dependencies
├── .env.example            # API key template
└── README.md
```

## 🔄 How It Works

```
Upload PDF
    │
    ▼
PyPDFLoader (LangChain)
— extracts text page by page
    │
    ▼
RecursiveCharacterTextSplitter
— splits into 800-word chunks, 150 overlap
    │
    ▼
Google Gemini text-embedding-004
— converts each chunk → 768-dim vector
    │
    ▼
FAISS IndexFlatIP
— stores vectors in memory (Inner Product / cosine similarity)
    │
    ▼
User asks question
— question → embedding → FAISS search → top-5 chunks retrieved
    │
    ▼
Gemini gemini-1.5-flash
— context + question → grounded answer with source citations
```

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `GOOGLE_API_KEY` error | Add key to `.env` file |
| PDF not loading | Make sure it's a text-based PDF (not scanned image) |
| Slow first run | HuggingFace model downloading — wait ~1 min |
| Port in use | `streamlit run app.py --server.port 8502` |

## 📝 Usage Tips

- Upload multiple PDFs — they're all searched together
- Ask specific questions for best results
- Check "Show source chunks" to verify where answers come from
- Adjust "Top chunks to retrieve" slider for more/less context
