"""Walk-forward por cliente y temporal.

Train: tickets de las semanas [1, train_until]
Eval : queries con week >= eval_from
Las features personales se construyen SOLO con tickets anteriores a la query.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import BaselineSearch
from .features import build_customer_profiles, compute_personal_features
from .metrics import mrr, ndcg_at_k
from .reranker import PersonalReranker


def _train_personal_dataset(baseline: BaselineSearch, profiles_by_week: dict,
                            queries_train: pd.DataFrame, catalog: pd.DataFrame,
                            top_k: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Genera dataset (X, y) para entrenar el re-ranker personal.

    X = [score_baseline_norm, 7 features personales]
    y = relevancia binaria (1 si ese candidato es el ideal del cliente, 0 si no)
    """
    rows_X, rows_y = [], []
    for _, q in queries_train.iterrows():
        cid = int(q["customer_id"])
        week = int(q["week"])
        ideal = int(q["ideal_product_id"])
        profile = profiles_by_week[week].get(cid)
        if profile is None:
            continue
        baseline_ranking = baseline.search(q["query"], k=top_k)
        cand_ids = [pid for pid, _ in baseline_ranking]
        if not cand_ids:
            continue
        base_scores = np.array([s for _, s in baseline_ranking])
        rng_lo, rng_hi = base_scores.min(), base_scores.max()
        if rng_hi > rng_lo:
            base_norm = (base_scores - rng_lo) / (rng_hi - rng_lo)
        else:
            base_norm = np.zeros_like(base_scores)
        feats = compute_personal_features(profile, catalog, cand_ids, current_week=week)
        # Concatena baseline_norm + 7 features
        X = np.column_stack([base_norm.reshape(-1, 1), feats])
        y = np.array([1.0 if pid == ideal else 0.0 for pid in cand_ids])
        rows_X.append(X)
        rows_y.append(y)
    if not rows_X:
        return np.zeros((0, 8)), np.zeros((0,))
    return np.vstack(rows_X), np.concatenate(rows_y)


def walk_forward_eval(catalog: pd.DataFrame, customers: pd.DataFrame,
                      tickets: pd.DataFrame, queries: pd.DataFrame,
                      train_until: int = 6, top_k: int = 20,
                      blend_alpha: float = 0.55, verbose: bool = True) -> dict:
    """Devuelve métricas baseline vs personalizado, agregadas y por segmento."""
    queries = queries.copy()
    queries_train = queries[queries["week"] <= train_until]
    queries_eval = queries[queries["week"] > train_until]

    # Baseline se entrena con TODOS los tickets <= train_until
    train_tickets = tickets[tickets["week"] <= train_until]
    baseline = BaselineSearch(top_final=top_k).fit(catalog, train_tickets)

    # Perfiles personales por semana (semana k usa tickets < k)
    weeks_in_use = sorted(queries_train["week"].unique().tolist() +
                          queries_eval["week"].unique().tolist())
    profiles_by_week = {
        w: build_customer_profiles(customers, tickets, catalog, until_week=int(w))
        for w in weeks_in_use
    }

    # Entrena re-ranker personal con queries_train
    if verbose:
        print(f"[wf] entrenando re-ranker personal con {len(queries_train)} queries train")
    X_train, y_train = _train_personal_dataset(
        baseline, profiles_by_week, queries_train, catalog, top_k=top_k
    )
    reranker = PersonalReranker(blend_alpha=blend_alpha)
    if len(X_train) > 0 and y_train.sum() > 0:
        reranker.fit(X_train, y_train)
    elif verbose:
        print("[wf] sin datos para entrenar reranker, fallback heurístico")

    # Evaluación
    rows = []
    for _, q in queries_eval.iterrows():
        cid = int(q["customer_id"])
        week = int(q["week"])
        ideal = int(q["ideal_product_id"])
        baseline_ranking = baseline.search(q["query"], k=top_k)
        rank_ids_base = [pid for pid, _ in baseline_ranking]
        profile = profiles_by_week[week].get(cid)
        if profile is None:
            rank_ids_pers = rank_ids_base
        else:
            personal_ranking = reranker.rerank(baseline_ranking, profile, catalog, current_week=week)
            rank_ids_pers = [pid for pid, _ in personal_ranking]
        seg = str(customers[customers["customer_id"] == cid]["segment"].iloc[0])
        rows.append({
            "customer_id": cid, "segment": seg, "week": week,
            "mrr_base": mrr(rank_ids_base, ideal),
            "mrr_pers": mrr(rank_ids_pers, ideal),
            "ndcg_base": ndcg_at_k(rank_ids_base, ideal, k=10),
            "ndcg_pers": ndcg_at_k(rank_ids_pers, ideal, k=10),
        })
    df = pd.DataFrame(rows)

    overall = {
        "n_eval": int(len(df)),
        "MRR_baseline": float(df["mrr_base"].mean()) if len(df) else 0.0,
        "MRR_personal": float(df["mrr_pers"].mean()) if len(df) else 0.0,
        "NDCG10_baseline": float(df["ndcg_base"].mean()) if len(df) else 0.0,
        "NDCG10_personal": float(df["ndcg_pers"].mean()) if len(df) else 0.0,
    }
    by_segment = df.groupby("segment").agg(
        n=("mrr_base", "size"),
        mrr_base=("mrr_base", "mean"),
        mrr_pers=("mrr_pers", "mean"),
        ndcg_base=("ndcg_base", "mean"),
        ndcg_pers=("ndcg_pers", "mean"),
    ).reset_index()

    # Guardrail −2% del playbook
    guardrail_passed = (
        overall["MRR_personal"] >= overall["MRR_baseline"] * 0.98 and
        overall["NDCG10_personal"] >= overall["NDCG10_baseline"] * 0.98
    )

    return {
        "overall": overall,
        "by_segment": by_segment,
        "guardrail_passed": bool(guardrail_passed),
        "raw": df,
    }
