import io
import tempfile
import os
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdfs(uploaded_files) -> List[Dict[str, Any]]:
    """
    Process a list of uploaded Streamlit PDF files.
    Returns a list of result dicts with chunks, page count, etc.
    """
    results = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    for file in uploaded_files:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file.read())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            pages = loader.load()

            os.unlink(tmp_path)

            chunks_raw = splitter.split_documents(pages)

            chunks = []
            for i, chunk in enumerate(chunks_raw):
                text = chunk.page_content.strip()
                if len(text) > 50:
                    chunks.append({
                        "id": f"{file.name}_{i}",
                        "text": text,
                        "source": file.name,
                        "page": chunk.metadata.get("page", 0) + 1
                    })

            results.append({
                "name": file.name,
                "status": "success",
                "pages": len(pages),
                "chunk_count": len(chunks),
                "chunks": chunks
            })

        except Exception as e:
            results.append({
                "name": file.name,
                "status": "error",
                "error": str(e),
                "pages": 0,
                "chunk_count": 0,
                "chunks": []
            })

    return results


def get_pdf_stats(processed_files: List[Dict]) -> Dict[str, int]:
    return {
        "total_docs": len(processed_files),
        "total_pages": sum(d.get("pages", 0) for d in processed_files),
        "total_chunks": sum(d.get("chunks", 0) for d in processed_files)
    }
