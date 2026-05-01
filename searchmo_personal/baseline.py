"""Baseline = simulación funcional del pipeline SearchMO.

BM25 (vectorizado, sparse) + TF-IDF (simulación del semántico e5) → Reciprocal
Rank Fusion → HistGradientBoosting (simulación del CatBoost YetiRank) entrenado
con clicks/compras agregados.

Pendiente real en producción: sustituir TF-IDF por ONNX e5-small y GBDT por
CatBoost YetiRank con sus 14 features.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer


def _tokenize(text: str) -> list[str]:
    return [t for t in text.lower().replace("_", " ").split() if t]


@dataclass
class _BM25:
    """BM25 vectorizado con scipy sparse.

    Mantiene la misma decisión que SearchMO original: k1 = 0.5, b = 0.0
    (sin normalización por longitud — el catálogo Mercadona tiene nombres
    muy homogéneos en longitud).
    """
    k1: float = 0.5
    b: float = 0.0
    vocab: dict[str, int] | None = None
    idf: np.ndarray | None = None  # (V,)
    tf_csr: sp.csr_matrix | None = None  # (N, V) — tf por (doc, term)
    avgdl: float = 0.0
    dl: np.ndarray | None = None  # (N,)
    N: int = 0

    def fit(self, docs: list[str]) -> "_BM25":
        tokenized = [_tokenize(d) for d in docs]
        self.N = len(tokenized)
        self.dl = np.asarray([len(d) for d in tokenized], dtype=np.float64)
        self.avgdl = float(self.dl.mean()) or 1.0

        vocab: dict[str, int] = {}
        rows, cols, data = [], [], []
        df_count: Counter = Counter()
        for i, doc in enumerate(tokenized):
            if not doc:
                continue
            tf_local = Counter(doc)
            for term, tf in tf_local.items():
                idx = vocab.get(term)
                if idx is None:
                    idx = len(vocab)
                    vocab[term] = idx
                rows.append(i)
                cols.append(idx)
                data.append(tf)
                df_count[term] += 1

        V = len(vocab)
        self.vocab = vocab
        self.tf_csr = sp.csr_matrix(
            (np.asarray(data, dtype=np.float64), (rows, cols)),
            shape=(self.N, V),
        )
        idf = np.zeros(V, dtype=np.float64)
        for term, idx in vocab.items():
            df = df_count[term]
            idf[idx] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
        self.idf = idf
        return self

    def _query_term_indices(self, query: str) -> list[int]:
        if self.vocab is None:
            return []
        return [self.vocab[t] for t in _tokenize(query) if t in self.vocab]

    def score(self, query: str) -> np.ndarray:
        """Scores BM25 contra todos los docs. Vectorizado.

        Con b=0, el denominador no depende de dl ni del documento:
        score = sum_t idf[t] * tf[t,d] * (k1+1) / (tf[t,d] + k1)
        """
        assert self.tf_csr is not None and self.idf is not None
        idxs = self._query_term_indices(query)
        if not idxs:
            return np.zeros(self.N, dtype=np.float64)

        sub = self.tf_csr[:, idxs]  # (N, |q|)
        if self.b == 0.0:
            num = sub.multiply(self.k1 + 1.0)
            den = sub.copy()
            den.data = den.data + self.k1
            ratio = num.multiply(den.power(-1))  # tf*(k1+1) / (tf+k1)
            weighted = ratio.multiply(self.idf[idxs])  # idf por término
            return np.asarray(weighted.sum(axis=1)).ravel()
        # Caso general (no usado en el playbook actual, pero correcto).
        scores = np.zeros(self.N, dtype=np.float64)
        sub_dense = sub.toarray()
        norm = 1 - self.b + self.b * self.dl / self.avgdl
        for col, gidx in enumerate(idxs):
            tf = sub_dense[:, col]
            den = tf + self.k1 * norm
            with np.errstate(divide="ignore", invalid="ignore"):
                contrib = self.idf[gidx] * tf * (self.k1 + 1) / np.where(den > 0, den, 1.0)
            scores += np.where(tf > 0, contrib, 0.0)
        return scores

    def score_batch(self, queries: list[str]) -> np.ndarray:
        """Devuelve matriz (n_queries, N) con scores BM25 de cada query.

        Construye una matriz dispersa de queries (n_q, V) y multiplica por la
        contribución de cada (doc, term) precomputada. Mucho más rápido que
        llamar a score() en bucle.
        """
        assert self.tf_csr is not None and self.idf is not None and self.vocab is not None
        if self.b != 0.0:
            return np.vstack([self.score(q) for q in queries])

        # Contribución por (doc, term) precomputable cuando b=0:
        # contrib[d,t] = idf[t] * tf[d,t] * (k1+1) / (tf[d,t] + k1)
        tf = self.tf_csr
        # Construir contrib como sparse manteniendo la misma estructura.
        contrib = tf.copy().astype(np.float64)
        contrib.data = (
            contrib.data * (self.k1 + 1.0) / (contrib.data + self.k1)
        )
        contrib = contrib.multiply(self.idf)  # multiplica columna por idf[t]
        contrib = sp.csr_matrix(contrib)

        # Q sparse (n_q, V): 1 si la query contiene el término, 0 si no
        rows, cols = [], []
        for qi, q in enumerate(queries):
            seen: set[int] = set()
            for t in _tokenize(q):
                idx = self.vocab.get(t)
                if idx is None or idx in seen:
                    continue
                seen.add(idx)
                rows.append(qi)
                cols.append(idx)
        Q = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)),
            shape=(len(queries), len(self.vocab)),
        )
        # scores[q, d] = sum_t Q[q,t] * contrib[d,t] = (Q @ contrib.T)[q, d]
        return (Q @ contrib.T).toarray()


def _rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion."""
    out: dict[int, float] = {}
    for ranks in rank_lists:
        for pos, pid in enumerate(ranks):
            out[pid] = out.get(pid, 0.0) + 1.0 / (k + pos + 1)
    return out


class BaselineSearch:
    """Pipeline genérico SearchMO simulado."""

    def __init__(self, top_lex: int = 100, top_sem: int = 50, top_final: int = 20):
        self.top_lex = top_lex
        self.top_sem = top_sem
        self.top_final = top_final
        self.bm25 = _BM25()
        self.tfidf: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self.gbdt = HistGradientBoostingRegressor(max_depth=6, max_iter=120, learning_rate=0.08)
        self.catalog: pd.DataFrame | None = None
        self._search_cache: dict[tuple[str, int], list[tuple[int, float]]] = {}

    def fit(self, catalog: pd.DataFrame, tickets: pd.DataFrame) -> "BaselineSearch":
        self.catalog = catalog.reset_index(drop=True)
        names = self.catalog["name"].tolist()
        self.bm25.fit(names)
        self.tfidf = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        self._tfidf_matrix = self.tfidf.fit_transform(names)

        # Popularidad agregada (clicks/compras) — proxy: total qty por producto.
        pop = tickets.groupby("product_id")["qty"].sum().to_dict()
        self.catalog["popularity"] = self.catalog["product_id"].map(pop).fillna(0).astype(float)
        pop_max = max(float(self.catalog["popularity"].max()), 1.0)
        self.catalog["popularity_norm"] = self.catalog["popularity"] / pop_max

        # Entrena GBDT genérico sobre features léxicos+semánticos+popularidad.
        # Etiqueta sintética: relevancia agregada = popularidad normalizada.
        # En el SearchMO real el ranker se entrena con clicks IPW-corregidos y compras.
        X, y = self._train_data(tickets)
        self.gbdt.fit(X, y)
        return self

    def _train_data(self, tickets: pd.DataFrame):
        """Construye matrices de entrenamiento vectorizadas.

        Para cada categoría única, genera una fila por producto con
        [bm25, sem, popularity_norm, price] y label = popularidad_norm * (1.0
        si el producto pertenece a esa categoría, 0.05 en otro caso).

        Coste antes: O(n_cats × N × |q|) con bucles Python + iloc por columna.
        Coste ahora: O(n_cats × |q|_total) con BLAS vía sparse.
        """
        assert self.catalog is not None and self.tfidf is not None and self._tfidf_matrix is not None

        cats = list(self.catalog["category"].unique())
        n_cats = len(cats)
        N = len(self.catalog)

        pop_norm = self.catalog["popularity_norm"].to_numpy(dtype=np.float64)
        prices = self.catalog["price"].to_numpy(dtype=np.float64)
        cat_arr = self.catalog["category"].to_numpy()

        # BM25 batch: (n_cats, N)
        bm_matrix = self.bm25.score_batch(cats)

        # TF-IDF semántico batch: (n_cats, N)
        q_matrix = self.tfidf.transform(cats)  # (n_cats, V_tfidf)
        sem_matrix = (q_matrix @ self._tfidf_matrix.T).toarray()  # (n_cats, N)

        # Apilado vectorizado
        bm_flat = bm_matrix.ravel()  # (n_cats * N,)
        sem_flat = sem_matrix.ravel()
        pop_flat = np.tile(pop_norm, n_cats)
        price_flat = np.tile(prices, n_cats)

        X = np.column_stack([bm_flat, sem_flat, pop_flat, price_flat])

        # Labels: pop_norm × (1.0 si match cat, 0.05 si no)
        match_matrix = np.zeros((n_cats, N), dtype=np.float64)
        for ci, cat in enumerate(cats):
            match_matrix[ci] = (cat_arr == cat).astype(np.float64)
        weight = match_matrix * 0.95 + 0.05  # 1.0 si match, 0.05 si no
        y = (np.tile(pop_norm, (n_cats, 1)) * weight).ravel()

        return X, y

    def search(self, query: str, k: int | None = None) -> list[tuple[int, float]]:
        assert self.catalog is not None and self.tfidf is not None
        k = k or self.top_final
        cache_key = (query, k)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        bm = self.bm25.score(query)
        q_vec = self.tfidf.transform([query])
        sem = (self._tfidf_matrix @ q_vec.T).toarray().ravel()  # type: ignore

        lex_top = np.argsort(-bm)[: self.top_lex]
        sem_top = np.argsort(-sem)[: self.top_sem]
        fused = _rrf([list(lex_top), list(sem_top)])
        candidates = sorted(fused.items(), key=lambda kv: -kv[1])[: max(60, k)]

        cand_ids = [c[0] for c in candidates]
        feats = np.column_stack([
            bm[cand_ids],
            sem[cand_ids],
            self.catalog.iloc[cand_ids]["popularity_norm"].to_numpy(),
            self.catalog.iloc[cand_ids]["price"].to_numpy(),
        ])
        scores = self.gbdt.predict(feats)
        order = np.argsort(-scores)
        out = [(int(self.catalog.iloc[cand_ids[i]]["product_id"]), float(scores[i])) for i in order]
        out = out[:k]
        self._search_cache[cache_key] = out
        return out
