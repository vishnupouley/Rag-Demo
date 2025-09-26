import os
import hashlib
import numpy as np
import json
from typing import List, Optional, Tuple

# -----------------------------------
# Helper functions: chunking (unchanged)
# -----------------------------------
def chunk_text_by_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]

def chunk_text_by_chars(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    chunks = []
    i = 0
    L = len(text)
    while i < L:
        end = min(L, i + max_chars)
        chunk = text[i:end].strip()
        if chunk:
            chunks.append(chunk)
        i = end - overlap
        if i < 0:
            i = end
    return chunks

# -----------------------------------
# Caching functions for paragraphs & embeddings
# -----------------------------------
def _cache_key(text_id: str) -> str:
    return hashlib.sha1(text_id.encode("utf-8")).hexdigest()

def save_cache(title_chunkstyle: str, paragraphs: List[str], embeddings: np.ndarray, revision_ts: Optional[str] = None, CACHE_DIR: str = "emb_cache") -> None:
    key = _cache_key(title_chunkstyle)
    path = os.path.join(CACHE_DIR, f"{key}.npz")
    np.savez_compressed(path,
                       paragraphs=np.array(paragraphs, dtype=object),
                       embeddings=embeddings.astype("float32"))
    if revision_ts:
        meta_path = os.path.join(CACHE_DIR, f"{key}.meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"revision": revision_ts}, f)

def load_cache(title_chunkstyle: str, CACHE_DIR: str = "emb_cache") -> Optional[Tuple[List[str], np.ndarray, Optional[str]]]:
    key = _cache_key(title_chunkstyle)
    path = os.path.join(CACHE_DIR, f"{key}.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    paras = data["paragraphs"].tolist()
    embs = data["embeddings"]
    meta_path = os.path.join(CACHE_DIR, f"{key}.meta.json")
    rev = None
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                rev = json.load(f).get("revision")
        except Exception:
            rev = None
    return paras, embs, rev