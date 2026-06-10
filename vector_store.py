import os
import re
import math
import pickle
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path

import faiss


FAISS_INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "faiss_metadata.pkl"


# ── Lightweight TF-IDF fallback (no torch / transformers needed) ─────────────
class TFIDFEmbeddings:
    """
    Pure-Python TF-IDF vectoriser.
    Used as fallback when no GOOGLE_API_KEY is present.
    Dimension = vocab size (capped at MAX_FEATURES).
    """
    MAX_FEATURES = 4096

    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self._corpus_texts: List[str] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b[a-z]{3,}\b", text.lower())

    def fit(self, texts: List[str]):
        df: Dict[str, int] = {}
        for text in texts:
            for w in set(self._tokenize(text)):
                df[w] = df.get(w, 0) + 1
        # keep most-common words up to MAX_FEATURES
        sorted_words = sorted(df.items(), key=lambda x: -x[1])
        self.vocab = {w: i for i, (w, _) in enumerate(sorted_words[: self.MAX_FEATURES])}
        N = len(texts)
        self.idf = np.array(
            [math.log((N + 1) / (df.get(w, 0) + 1)) + 1 for w in self.vocab],
            dtype=np.float32,
        )

    def _vectorize(self, text: str) -> np.ndarray:
        tokens = self._tokenize(text)
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for t in tokens:
            if t in self.vocab:
                vec[self.vocab[t]] += 1
        if tokens:
            vec /= len(tokens)
        vec *= self.idf
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Fit on first batch if vocab is empty
        if not self.vocab:
            self.fit(texts)
        return [self._vectorize(t).tolist() for t in texts]

    def embed_query(self, text: str) -> List[float]:
        if not self.vocab:
            return [0.0] * self.MAX_FEATURES
        # Always returns exactly len(vocab) dims — same as embed_documents
        return self._vectorize(text).tolist()


# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    FAISS-backed vector store.
    Uses Google Gemini embeddings (embedding-001) when GOOGLE_API_KEY is set.
    Falls back to a lightweight in-process TF-IDF embedder otherwise
    (no PyTorch / sentence-transformers required).
    """

    def __init__(self):
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: List[Dict] = []
        self.embeddings = self._init_embeddings()
        self.dimension: Optional[int] = None

    def _init_embeddings(self):
        google_key = os.getenv("GOOGLE_API_KEY")
        if google_key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            print("Using Google Gemini embeddings (embedding-001)")
            return GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=google_key,
            )
        else:
            print("GOOGLE_API_KEY not found — using built-in TF-IDF embeddings (no install needed)")
            return TFIDFEmbeddings()

    def _get_embedding(self, text: str) -> np.ndarray:
        vec = self.embeddings.embed_query(text)
        return np.array(vec, dtype=np.float32)

    def _get_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        vecs = self.embeddings.embed_documents(texts)
        return np.array(vecs, dtype=np.float32)

    def add_documents(self, chunks: List[Dict], source_name: str):
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        embeddings = self._get_embeddings_batch(texts)

        if self.index is None:
            self.dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)

        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        for chunk in chunks:
            self.metadata.append(chunk)

        print(f"Added {len(chunks)} chunks from '{source_name}'. Total: {self.index.ntotal}")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.index is None or self.index.ntotal == 0:
            return []

        q_vec = self._get_embedding(query).reshape(1, -1)

        # Guarantee query vector matches the stored FAISS index dimension
        idx_dim = self.index.d
        if q_vec.shape[1] < idx_dim:
            q_vec = np.pad(q_vec, ((0, 0), (0, idx_dim - q_vec.shape[1])))
        elif q_vec.shape[1] > idx_dim:
            q_vec = q_vec[:, :idx_dim]

        faiss.normalize_L2(q_vec)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx].copy()
            meta["score"] = float(score)
            results.append(meta)

        return results

    def save(self, directory: str = "."):
        if self.index is None:
            return
        faiss.write_index(self.index, str(Path(directory) / FAISS_INDEX_PATH))
        with open(Path(directory) / METADATA_PATH, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"Saved FAISS index to {directory}/")

    def load(self, directory: str = "."):
        idx_path = Path(directory) / FAISS_INDEX_PATH
        meta_path = Path(directory) / METADATA_PATH
        if idx_path.exists() and meta_path.exists():
            self.index = faiss.read_index(str(idx_path))
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
            print(f"Loaded FAISS index: {self.index.ntotal} vectors")
            return True
        return False

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal if self.index else 0
