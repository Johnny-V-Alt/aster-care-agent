"""Inspectable retrieval baselines for the fictional Aster Hub S1 corpus.

Offline vector retrieval is TF-IDF + truncated SVD (LSA), not a pretrained
semantic embedding model. The reranker is a deterministic lexical heuristic,
not a neural cross encoder. Neither score nor ``relevance`` is a probability.
Optional remote embeddings use an OpenAI-compatible /embeddings endpoint;
failures explicitly fall back to the local baseline via ``backend`` metadata.
"""
from __future__ import annotations

from collections import Counter
import math
import re
import threading
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _clean(text: str) -> str:
    text = str(text).lower().replace("wi-fi", "wifi")
    # Punctuation n-grams such as "票。" must not make an unrelated stock
    # question appear semantically close to an invoice document.
    return re.sub(r"[^a-z0-9\u4e00-\u9fff.\-]+", " ", text).strip()


def _terms(text: str) -> list[str]:
    """Latin words/numbers and Chinese bigrams; no hidden gold-query aliases."""
    text = _clean(text)
    result = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text)
    for segment in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(segment) == 1:
            result.append(segment)
        else:
            result.extend(segment[i:i + 2] for i in range(len(segment) - 1))
    return result


class Retriever:
    MODES = ("vector", "hybrid", "hybrid_rerank")

    def __init__(self, documents: list[dict], embedding_config: dict | None = None):
        self._lock = threading.RLock()
        self.embedding_config = embedding_config or {}
        self._remote_query_cache: dict[str, np.ndarray] = {}
        self._remote_docs: np.ndarray | None = None
        self.remote_error: str | None = None
        self.backend = "local_tfidf_svd"
        self.replace_documents(documents)

    def replace_documents(self, documents: list[dict]) -> None:
        with self._lock:
            self.documents = [dict(d) for d in documents if d.get("active", True)]
            self._remote_docs = None
            self._remote_query_cache.clear()
            self.backend = "local_tfidf_svd"
            self.remote_error = None
            texts = [_clean(f"{d.get('title', '')} {d.get('title', '')} {d.get('text', '')}")
                     for d in self.documents]
            self._term_counts = [Counter(_terms(t)) for t in texts]
            self._lengths = np.array([sum(c.values()) for c in self._term_counts], dtype=float)
            self._avg_length = max(1.0, float(self._lengths.mean())) if texts else 1.0
            df = Counter(term for counts in self._term_counts for term in counts)
            n = len(texts)
            self._idf = {term: math.log(1 + (n - freq + .5) / (freq + .5))
                         for term, freq in df.items()}
            self._vectorizer = None
            self._svd = None
            self._matrix = np.empty((0, 0))
            if texts:
                self._vectorizer = TfidfVectorizer(
                    analyzer="char", ngram_range=(2, 4), sublinear_tf=True,
                    min_df=1, max_features=24000, lowercase=True,
                )
                tfidf = self._vectorizer.fit_transform(texts)
                dimensions = min(64, len(texts) - 1, tfidf.shape[1] - 1)
                if dimensions >= 2:
                    self._svd = TruncatedSVD(n_components=dimensions, random_state=17)
                    self._matrix = normalize(self._svd.fit_transform(tfidf))
                else:
                    self._matrix = normalize(tfidf.toarray())
            config = self.embedding_config
            if texts and config.get("base_url") and config.get("model"):
                try:
                    self._remote_docs = self._embed(texts)
                    self.backend = "remote_embeddings:" + str(config["model"])
                except Exception as exc:
                    # Never put endpoint credentials or raw response bodies into logs.
                    self.remote_error = type(exc).__name__
                    self.backend = "local_tfidf_svd (remote embeddings unavailable)"

    def _embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        cfg = self.embedding_config
        headers = {"Authorization": "Bearer " + str(cfg.get("api_key", ""))}
        timeout = max(1.0, min(float(cfg.get("timeout", 15)), 60))
        url = str(cfg["base_url"]).rstrip("/") + "/embeddings"
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, headers=headers,
                                   json={"model": cfg["model"], "input": texts})
            response.raise_for_status()
            records = sorted(response.json()["data"], key=lambda r: r["index"])
            indices = [r["index"] for r in records]
            if indices != list(range(len(texts))):
                raise ValueError("Embedding count/index mismatch")
            array = np.asarray([r["embedding"] for r in records], dtype=float)
            if array.ndim != 2 or not array.shape[1] or not np.isfinite(array).all():
                raise ValueError("Invalid embedding matrix")
            return normalize(array)

    def _vector_scores(self, query: str) -> np.ndarray:
        local = np.zeros(len(self.documents))
        if self._vectorizer is not None:
            vector = self._vectorizer.transform([_clean(query)])
            if self._svd is not None:
                vector = normalize(self._svd.transform(vector))
            else:
                vector = normalize(vector.toarray())
            local = np.clip((self._matrix @ vector.T).ravel(), 0, 1)
        if self._remote_docs is not None:
            try:
                if query not in self._remote_query_cache:
                    if len(self._remote_query_cache) >= 256:
                        self._remote_query_cache.pop(next(iter(self._remote_query_cache)))
                    self._remote_query_cache[query] = self._embed([query])[0]
                scores = self._remote_docs @ self._remote_query_cache[query]
                self.backend = "remote_embeddings:" + str(self.embedding_config["model"])
                return np.clip(scores, 0, 1)
            except Exception as exc:
                self.remote_error = type(exc).__name__
                self.backend = "local_tfidf_svd (remote query embedding unavailable)"
        return local

    def _bm25_scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.documents))
        for term in set(_terms(query)):
            idf = self._idf.get(term, 0)
            for i, counts in enumerate(self._term_counts):
                freq = counts.get(term, 0)
                if freq:
                    denom = freq + 1.5 * (1 - .75 + .75 * self._lengths[i] / self._avg_length)
                    result[i] += idf * freq * 2.5 / denom
        return result

    @staticmethod
    def _coverage(query: str, text: str) -> float:
        terms = set(_terms(query))
        return len(terms & set(_terms(text))) / len(terms) if terms else 0.0

    def search(self, query: str, mode: str = "hybrid_rerank", top_k: int = 4) -> list[dict]:
        if mode not in self.MODES:
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if not isinstance(query, str) or not query.strip():
            return []
        top_k = max(1, min(int(top_k), 20))
        with self._lock:
            if not self.documents:
                return []
            vector = self._vector_scores(query)
            bm25 = self._bm25_scores(query)
            v_order = np.argsort(-vector, kind="stable")
            b_order = np.argsort(-bm25, kind="stable")
            fusion = np.zeros(len(self.documents))
            for scores, order in ((vector, v_order), (bm25, b_order)):
                for rank, idx in enumerate(order):
                    if scores[idx] > 0:
                        fusion[idx] += 1 / (60 + rank + 1)
            # Normalize RRF for a legible display score; ordering is unchanged.
            fusion /= 2 / 61
            coverage = np.array([self._coverage(query, f"{d['title']} {d['text']}")
                                 for d in self.documents])
            title_coverage = np.array([self._coverage(query, d['title'])
                                       for d in self.documents])
            if mode == "vector":
                scores = vector
            elif mode == "hybrid":
                scores = fusion
            else:
                scores = .45 * fusion + .35 * coverage + .20 * title_coverage
            order = np.argsort(-scores, kind="stable")[:top_k]
            result = []
            for idx in order:
                if vector[idx] <= 0 and bm25[idx] <= 0:
                    continue
                # LSA projects out-of-vocabulary text into a small subspace and
                # can produce large cosines from a single shared word. Bound
                # this demo indicator by actual lexical support rather than
                # treating a high vector cosine as confidence.
                evidence = float(coverage[idx]) * (.5 + .5 * float(vector[idx]))
                item = dict(self.documents[idx])
                item.update({
                    "score": round(float(scores[idx]), 6),
                    "evidence_strength": round(evidence, 6),
                    "retrieval_scores": {
                        "vector_cosine": round(float(vector[idx]), 6),
                        "bm25": round(float(bm25[idx]), 6),
                        "rrf_normalized": round(float(fusion[idx]), 6),
                        "query_coverage": round(float(coverage[idx]), 6),
                        "reranker": "local_lexical_coverage" if mode == "hybrid_rerank" else None,
                        "embedding_backend": self.backend,
                    },
                })
                result.append(item)
            return result

    def relevance(self, query: str, results: list[dict]) -> float:
        """Uncalibrated evidence indicator for a demo gate; never a confidence probability."""
        if not query.strip() or not results:
            return 0.0
        return max(float(item.get("evidence_strength", 0)) for item in results)
