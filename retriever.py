import os
import hashlib
import faiss
import numpy as np
from typing import List, Optional, Tuple
from sentence_transformers import SentenceTransformer
import wikipediaapi
from utilities import (
    chunk_text_by_paragraphs,
    chunk_text_by_chars,
    load_cache,
    save_cache,
)

CACHE_DIR = "emb_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Wikipedia user agent fix
WIKIPEDIA_USER_AGENT = os.getenv(
    "WIKIPEDIA_USER_AGENT",
    "RAGDemo/0.1 (vishnupouley@gmail.com)"  # replace contact if you want
)

# -----------------------------------
# Retriever class with persisted FAISS index
# -----------------------------------
class Retriever:
    def __init__(self, embed_model_name: str):
        print("Loading embedding model:", embed_model_name)
        self.embed_model = SentenceTransformer(embed_model_name)
        self.index = None
        self.paragraphs: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def _index_path(self, title: str, chunk_style: str) -> str:
        key = hashlib.sha1(f"{title}-{chunk_style}".encode("utf-8")).hexdigest()
        return os.path.join(CACHE_DIR, f"{key}.faiss")

    def load_wikipedia(self, title: str, chunk_style: str = "paragraphs"):
        wiki = wikipediaapi.Wikipedia(user_agent=WIKIPEDIA_USER_AGENT, language="en")
        page = wiki.page(title)
        if not page.exists():
            raise ValueError(f"Wikipedia page '{title}' not found")
        text = page.text or ""
        if chunk_style == "paragraphs":
            paras = chunk_text_by_paragraphs(text)
        else:
            paras = chunk_text_by_chars(text)
        paras = [p for p in paras if len(p) > 20]
        self.paragraphs = paras
        return paras

    def prepare_embeddings_and_index(self, title: str, chunk_style: str = "paragraphs", force_recompute: bool = False) -> None:
        cache_id = f"{title}-{chunk_style}"
        cached = None if force_recompute else load_cache(cache_id)
        index_path = self._index_path(title, chunk_style)

        if cached and os.path.exists(index_path):
            self.paragraphs, self.embeddings = cached
            print(f"Loaded paragraphs & embeddings from cache: {len(self.paragraphs)} items.")
            print(f"Loading FAISS index from {index_path}")
            self.index = faiss.read_index(index_path)
            print("FAISS index loaded.")
        else:
            if not self.paragraphs:
                raise ValueError("No paragraphs loaded. Call load_wikipedia(...) first with matching chunk_style.")
            print("Computing embeddings...")
            embs = self.embed_model.encode(self.paragraphs, normalize_embeddings=True)
            embs = np.array(embs, dtype="float32")
            self.embeddings = embs
            save_cache(cache_id, self.paragraphs, self.embeddings)
            print("Embeddings saved to cache.")
            d = embs.shape[1]
            self.index = faiss.IndexFlatIP(d)
            self.index.add(embs)
            print(f"Saving FAISS index to {index_path}")
            faiss.write_index(self.index, index_path)
            print("Index saved.")

    def query(self, query_text: str, top_k: int = 3) -> Tuple[List[Tuple[int, float]], List[str]]:
        if self.index is None:
            raise ValueError("Index not prepared.")
        q = self.embed_model.encode([query_text], normalize_embeddings=True).astype("float32")
        D, I = self.index.search(q, top_k)
        indices = I[0].tolist()
        scores = D[0].tolist()
        texts = [self.paragraphs[idx] for idx in indices]
        return list(zip(indices, scores)), texts