import os
import hashlib
import faiss
import numpy as np
from typing import List, Optional, Tuple
from sentence_transformers import SentenceTransformer
import wikipediaapi
import requests
from dotenv import load_dotenv
from utilities import (
    chunk_text_by_paragraphs,
    chunk_text_by_chars,
    load_cache,
    save_cache,
)

CACHE_DIR = "emb_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

load_dotenv()

# Wikipedia user agent (must set in .env or default with contact)
WIKIPEDIA_USER_AGENT = os.getenv(
    "WIKIPEDIA_USER_AGENT",
    "RAGDemo/0.1 (vishnupouley@gmail.com)"
)

class Retriever:
    def __init__(self, embed_model_name: str):
        print("> Loading embedding model:", embed_model_name)
        self.embed_model = SentenceTransformer(embed_model_name)
        self.index: Optional[faiss.Index] = None
        self.paragraphs: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.latest_revision: Optional[str] = None

    def _index_path(self, title: str, chunk_style: str) -> str:
        key = hashlib.sha1(f"{title}-{chunk_style}".encode("utf-8")).hexdigest()
        return os.path.join(CACHE_DIR, f"{key}.faiss")

    def _get_wikipedia_latest_revision(self, title: str) -> Optional[str]:
        try:
            url = "https://en.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "format": "json",
                "titles": title,
                "prop": "revisions",
                "rvprop": "timestamp",
                "formatversion": 2,
                "rvlimit": 1,
            }
            headers = {"User-Agent": WIKIPEDIA_USER_AGENT}
            r = requests.get(url, params=params, headers=headers, timeout=10)
            r.raise_for_status()
            data = r.json()
            pages = data.get("query", {}).get("pages", [])
            if pages and "revisions" in pages[0] and pages[0]["revisions"]:
                return pages[0]["revisions"][0].get("timestamp")
            return None
        except Exception as e:
            print("Warning: failed to fetch revision timestamp:", e)
            return None

    def load_wikipedia(self, title: str, chunk_style: str = "paragraphs") -> List[str]:
        wiki = wikipediaapi.Wikipedia(user_agent=WIKIPEDIA_USER_AGENT, language="en")
        page = wiki.page(title)
        if not page.exists():
            raise ValueError(f"Wikipedia page '{title}' not found")
        lead = (page.summary or "").strip()
        full = (page.text or "").strip()
        if chunk_style == "paragraphs":
            paras = chunk_text_by_paragraphs(full)
            if lead and (len(paras) == 0 or lead not in paras[0]):
                paras.insert(0, lead)
        else:
            paras = chunk_text_by_chars(full)
            if lead and (len(paras) == 0 or lead not in paras[0]):
                paras.insert(0, lead)
        paras = [p for p in paras if len(p) > 20]
        self.paragraphs = paras
        self.latest_revision = self._get_wikipedia_latest_revision(title)
        return paras

    def prepare_embeddings_and_index(self, title: str, chunk_style: str = "paragraphs", force_recompute: bool = False) -> None:
        cache_id = f"{title}-{chunk_style}"
        cached = None if force_recompute else load_cache(cache_id)
        index_path = self._index_path(title, chunk_style)

        if cached:
            paras_cached, embs_cached, cached_rev = cached
        else:
            paras_cached = embs_cached = cached_rev = None

        if self.latest_revision is None:
            self.latest_revision = self._get_wikipedia_latest_revision(title)

        can_reuse = (cached is not None) and (os.path.exists(index_path)) and (cached_rev is not None) and (self.latest_revision is not None) and (cached_rev == self.latest_revision)

        if can_reuse:
            print("> Reusing cached embeddings & index (revision matched).")
            self.paragraphs, self.embeddings = paras_cached, embs_cached
            self.index = faiss.read_index(index_path)
            return

        if not self.paragraphs:
            raise ValueError("No paragraphs loaded. Call load_wikipedia(...) first.")

        print("> Computing embeddings (fresh) ...")
        embs = self.embed_model.encode(self.paragraphs, normalize_embeddings=True)
        embs = np.array(embs, dtype="float32")
        self.embeddings = embs
        save_cache(cache_id, self.paragraphs, self.embeddings, revision_ts=self.latest_revision)
        # Build FAISS index
        d = embs.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(embs)
        faiss.write_index(self.index, index_path)
        print("> Embeddings cached and FAISS index saved.")

    def query(self, query_text: str, top_k: int = 3) -> Tuple[List[Tuple[int, float]], List[str]]:
        if self.index is None:
            raise ValueError("Index not prepared. Call prepare_embeddings_and_index() first.")
        q = self.embed_model.encode([query_text], normalize_embeddings=True).astype("float32")
        D, I = self.index.search(q, top_k)
        indices = I[0].tolist()
        scores = D[0].tolist()
        texts = [self.paragraphs[idx] for idx in indices]
        return list(zip(indices, scores)), texts