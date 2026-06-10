import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv

from document_processor import process_pdfs, get_pdf_stats
from vector_store import VectorStore
from qa_engine import QAEngine

load_dotenv()

st.set_page_config(
    page_title="AI PDF Search Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .stat-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .answer-box {
        background: #f0f7ff;
        border-left: 4px solid #0066cc;
        border-radius: 0 8px 8px 0;
        padding: 1.2rem;
        margin: 1rem 0;
    }
    .source-chunk {
        background: #fff9e6;
        border: 1px solid #ffd700;
        border-radius: 6px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
    .history-item {
        background: #fafafa;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "qa_engine" not in st.session_state:
        st.session_state.qa_engine = QAEngine()
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []


def main():
    init_session_state()

    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0; font-size:1.8rem;">🔍 AI PDF Search Assistant</h1>
        <p style="margin:0.3rem 0 0; opacity:0.9;">Upload PDFs → Ask questions → Get AI-powered answers with source citations</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("📂 Document Manager")

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to index"
        )

        if uploaded_files:
            new_files = [
                f for f in uploaded_files
                if f.name not in [p["name"] for p in st.session_state.processed_files]
            ]
            if new_files:
                with st.spinner(f"Processing {len(new_files)} PDF(s)..."):
                    results = process_pdfs(new_files)
                    for result in results:
                        if result["status"] == "success":
                            st.session_state.vector_store.add_documents(
                                result["chunks"],
                                result["name"]
                            )
                            st.session_state.processed_files.append({
                                "name": result["name"],
                                "pages": result["pages"],
                                "chunks": result["chunk_count"],
                                "status": "✅ Ready"
                            })
                            st.success(f"✅ {result['name']} indexed!")
                        else:
                            st.error(f"❌ Failed: {result['name']} — {result['error']}")

        st.divider()
        if st.session_state.processed_files:
            st.subheader("📄 Indexed Documents")
            for doc in st.session_state.processed_files:
                with st.expander(f"📄 {doc['name'][:30]}..."):
                    st.write(f"**Pages:** {doc['pages']}")
                    st.write(f"**Chunks:** {doc['chunks']}")
                    st.write(f"**Status:** {doc['status']}")

        st.divider()
        st.subheader("⚙️ Search Settings")
        top_k = st.slider("Top chunks to retrieve", 1, 10, 5)
        show_sources = st.checkbox("Show source chunks", value=True)

        if st.button("🗑️ Clear All Documents", type="secondary"):
            st.session_state.vector_store = VectorStore()
            st.session_state.processed_files = []
            st.session_state.qa_history = []
            st.rerun()

    col1, col2, col3, col4 = st.columns(4)
    total_chunks = sum(d["chunks"] for d in st.session_state.processed_files)
    with col1:
        st.metric("📚 Documents", len(st.session_state.processed_files))
    with col2:
        total_pages = sum(d["pages"] for d in st.session_state.processed_files)
        st.metric("📖 Pages", total_pages)
    with col3:
        st.metric("🧩 Chunks", total_chunks)
    with col4:
        st.metric("❓ Questions", len(st.session_state.qa_history))

    st.divider()

    st.subheader("💬 Ask a Question")

    if not st.session_state.processed_files:
        st.info("👆 Upload PDF files in the sidebar to get started!")
    else:
        with st.form("question_form", clear_on_submit=True):
            question = st.text_area(
                "Your question",
                placeholder="e.g. What are the main conclusions? Summarize the methodology. What does the document say about X?",
                height=80,
                label_visibility="collapsed"
            )
            submitted = st.form_submit_button("🚀 Ask AI", type="primary", use_container_width=True)

        if submitted and question.strip():
            with st.spinner("🔍 Searching documents and generating answer..."):
                relevant_chunks = st.session_state.vector_store.search(question, top_k=top_k)

                if not relevant_chunks:
                    st.warning("No relevant content found. Try rephrasing your question.")
                else:
                    answer, sources_used = st.session_state.qa_engine.answer(question, relevant_chunks)

                    st.markdown("### 🤖 Answer")
                    st.markdown(f"""<div class="answer-box">{answer}</div>""", unsafe_allow_html=True)

                    if show_sources and relevant_chunks:
                        with st.expander("📎 Source Chunks Used", expanded=False):
                            for i, chunk in enumerate(relevant_chunks, 1):
                                st.markdown(f"""
                                <div class="source-chunk">
                                    <strong>Chunk {i} — {chunk['source']} (score: {chunk['score']:.3f})</strong><br>
                                    {chunk['text'][:400]}{"..." if len(chunk['text']) > 400 else ""}
                                </div>
                                """, unsafe_allow_html=True)

                    st.session_state.qa_history.insert(0, {
                        "question": question,
                        "answer": answer,
                        "sources": list(set(c["source"] for c in relevant_chunks))
                    })

    if st.session_state.qa_history:
        st.divider()
        st.subheader("📜 Question History")
        for i, item in enumerate(st.session_state.qa_history[:10]):
            with st.expander(f"Q{i+1}: {item['question'][:70]}...", expanded=(i == 0)):
                st.markdown(f"**Question:** {item['question']}")
                st.markdown(f"**Answer:** {item['answer']}")
                st.markdown(f"**Sources:** {', '.join(item['sources'])}")


if __name__ == "__main__":
    main()
