"""
MyOura - Cited health knowledge base.

Loads markdown entries from rag/knowledge/docs/*.md (entries separated by `---`,
with `id:`, `category:` and `source:` header lines) and searches them with
TF-IDF. Works offline with no API key; the OpenAI/Chroma RAG engine can ingest
the same entries when embeddings are available.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_DIR = Path(__file__).parent / "docs"
_REQUIRED = ("id", "category", "source")


def load_entries(docs_dir: Path = DOCS_DIR) -> List[Dict]:
    entries: List[Dict] = []
    for path in sorted(docs_dir.glob("*.md")):
        for block in path.read_text().split("\n---\n"):
            meta, body = {}, []
            for line in block.strip().splitlines():
                key, sep, val = line.partition(":")
                if sep and key in _REQUIRED and key not in meta and not body:
                    meta[key] = val.strip()
                else:
                    body.append(line)
            if not meta:
                continue
            missing = [k for k in _REQUIRED if k not in meta]
            if missing:
                raise ValueError(f"{path.name}: entry missing {missing}")
            entries.append({**meta, "text": " ".join(body).strip()})
    return entries


@lru_cache(maxsize=1)
def _index():
    entries = load_entries()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vec.fit_transform(f"{e['category']} {e['text']}" for e in entries)
    return entries, vec, matrix


def search(query: str, category: Optional[str] = None, k: int = 3, min_score: float = 0.05) -> List[Dict]:
    entries, vec, matrix = _index()
    scores = cosine_similarity(vec.transform([query]), matrix)[0]
    ranked = sorted(range(len(entries)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in ranked:
        if category and entries[i]["category"] != category:
            continue
        if scores[i] < min_score:
            break
        out.append({**entries[i], "score": float(scores[i])})
        if len(out) == k:
            break
    return out
