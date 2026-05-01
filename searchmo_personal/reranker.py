"""Re-ranker personal. GBDT pequeño que combina:
- score_baseline (del CatBoost YetiRank, normalizado)
- 7 features personales (features.py)

Si el cliente no tiene perfil → devuelve el ranking baseline intacto (riesgo 0).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import compute_personal_features


class PersonalReranker:
    def __init__(self, blend_alpha: float = 0.55):
        """blend_alpha es el peso del score personal sobre el baseline normalizado.

        El re-rank es siempre un blend; nunca anula al ranker general.
        """
        self.model = HistGradientBoostingRegressor(max_depth=4, max_iter=180, learning_rate=0.06)
        self.blend_alpha = float(blend_alpha)
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PersonalReranker":
        self.model.fit(X, y)
        self._fitted = True
        return self

    def rerank(self, baseline_ranking: list[tuple[int, float]],
               profile, catalog, current_week: int) -> list[tuple[int, float]]:
        if not baseline_ranking:
            return baseline_ranking
        # Pass-through si perfil vacío
        if not profile.repeat_freq and not profile.last_n_tokens:
            return baseline_ranking

        cand_ids = [pid for pid, _ in baseline_ranking]
        base_scores = np.array([s for _, s in baseline_ranking], dtype=np.float64)
        # Normaliza baseline a [0,1] de forma robusta
        if base_scores.max() > base_scores.min():
            base_norm = (base_scores - base_scores.min()) / (base_scores.max() - base_scores.min())
        else:
            base_norm = np.zeros_like(base_scores)

        feats = compute_personal_features(profile, catalog, cand_ids, current_week)
        if not self._fitted:
            # Fallback: si no entrenado, score personal = repeat_freq + segment_match
            personal_score = feats[:, 0] * 0.7 + feats[:, 2] * 0.3
        else:
            X = np.column_stack([base_norm, feats])
            personal_score = self.model.predict(X)
            # normaliza también
            if personal_score.max() > personal_score.min():
                personal_score = (personal_score - personal_score.min()) / \
                                 (personal_score.max() - personal_score.min())

        final = (1 - self.blend_alpha) * base_norm + self.blend_alpha * personal_score
        order = np.argsort(-final)
        return [(int(cand_ids[i]), float(final[i])) for i in order]
