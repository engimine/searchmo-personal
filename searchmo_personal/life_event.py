"""Módulo A — detección de transición vital del hogar.

Idea: la composición del ticket por categoría cambia cuando un hogar transita.
- Pareja → familia con menores: aparecen "infantil", "potitos", "pañales".
- Adulto → dieta especial: aparece "sin gluten", "vegano", desaparece "carne".
- Mudanza, cambio de jornada laboral: cambia el formato preferido.

Aproximación: ventana deslizante sobre la distribución de categorías compradas.
Comparamos las últimas N semanas con las anteriores y medimos divergencia. Si
supera un umbral, marcamos transición y candidato de nuevo segmento.

Salida explicable: el módulo dice qué SEÑALES detectaron la transición. Esto
alimenta la UI de explicabilidad (ver `explain.py`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Categorías-firma por tipo de evento. Si aparecen / desaparecen → señal.
# Eliminada "mudanza_a_familia" — sus keywords ("familiar", "pack", "litro") son
# demasiado genéricas en grocery y disparaban falsos positivos masivos.
LIFE_EVENT_SIGNATURES = {
    # Quitamos "infantil" suelto: matchea champú/colonia/yogures infantiles que
    # cualquier hogar puede comprar puntualmente. Dejamos firmas específicas.
    "nuevo_bebe": {"appear": ["pañal", "potitos", "papilla", "leche infantil",
                              "leche continuación", "comida infantil"],
                   "disappear": []},
    "dieta_sin_gluten": {"appear": ["sin gluten"], "disappear": []},
    "dieta_vegana": {"appear": ["bebida vegetal", "tofu", "soja", "avena",
                                "vegetal"], "disappear": ["carne", "pescado"]},
    "dieta_light": {"appear": ["desnatad", "0%", "light", "bajo en grasa"],
                    "disappear": []},
}


@dataclass
class LifeEventDetection:
    customer_id: int
    detected: bool
    event_type: str | None        # uno de LIFE_EVENT_SIGNATURES o None
    confidence: float              # 0..1
    week_detected: int | None
    signals_appear: list[str]
    signals_disappear: list[str]
    suggested_new_segment: str | None
    explanation: str


SEGMENT_FROM_EVENT = {
    "nuevo_bebe": "familia_menores",
    "dieta_sin_gluten": "dieta_especial",
    "dieta_vegana": "dieta_especial",
    "dieta_light": None,           # no cambia segmento, sólo preferencia
    "mudanza_a_familia": "familia_menores",
}


def _category_distribution(t: pd.DataFrame, catalog: pd.DataFrame) -> Counter:
    """Cuenta categorías compradas (ponderado por qty)."""
    cat_by_pid = catalog.set_index("product_id")["category"].to_dict()
    c = Counter()
    for _, row in t.iterrows():
        cat = cat_by_pid.get(int(row["product_id"]))
        if cat:
            c[cat] += int(row["qty"])
    return c


def detect_life_event(customer_id: int, tickets: pd.DataFrame, catalog: pd.DataFrame,
                      current_week: int, window: int = 3,
                      min_appearances: int = 4,
                      min_distinct_keywords: int = 1,
                      ratio_threshold: float = 2.0) -> LifeEventDetection:
    """Detecta posibles transiciones para un cliente concreto.

    Comparación más exigente que la versión inicial:
      - keyword cuenta como APPEARED si recent_count >= min_appearances Y
        recent_count >= ratio_threshold * prior_count (no sólo prior == 0).
      - se requieren al menos `min_distinct_keywords` firmas distintas.
      - keyword cuenta como DISAPPEARED si prior_count >= min_appearances Y
        prior_count >= ratio_threshold * recent_count.
    Compara las ventanas:
      recent = [current_week-window, current_week-1]
      prior  = [current_week-2*window, current_week-window-1]
    """
    t_cust = tickets[tickets["customer_id"] == customer_id]
    if t_cust.empty or current_week <= window + 1:
        return LifeEventDetection(customer_id, False, None, 0.0, None, [], [], None,
                                  "Histórico insuficiente.")

    recent = t_cust[(t_cust["week"] >= current_week - window) & (t_cust["week"] < current_week)]
    prior = t_cust[(t_cust["week"] >= current_week - 2 * window) & (t_cust["week"] < current_week - window)]
    if recent.empty:
        return LifeEventDetection(customer_id, False, None, 0.0, None, [], [], None,
                                  "Sin compras en la ventana reciente.")

    dist_recent = _category_distribution(recent, catalog)
    dist_prior = _category_distribution(prior, catalog)

    best_event = None
    best_conf = 0.0
    best_signals_appear: list[str] = []
    best_signals_disappear: list[str] = []
    for event, sigs in LIFE_EVENT_SIGNATURES.items():
        appear_hits, disappear_hits = [], []
        for kw in sigs["appear"]:
            recent_count = sum(v for c, v in dist_recent.items() if kw in c)
            prior_count = sum(v for c, v in dist_prior.items() if kw in c)
            if (recent_count >= min_appearances
                    and recent_count >= ratio_threshold * max(prior_count, 1)):
                appear_hits.append(kw)
        for kw in sigs["disappear"]:
            recent_count = sum(v for c, v in dist_recent.items() if kw in c)
            prior_count = sum(v for c, v in dist_prior.items() if kw in c)
            if (prior_count >= min_appearances
                    and prior_count >= ratio_threshold * max(recent_count, 1)):
                disappear_hits.append(kw)
        n_distinct = len(appear_hits) + len(disappear_hits)
        if n_distinct < min_distinct_keywords:
            continue
        n_signals_total = len(sigs["appear"]) + len(sigs["disappear"])
        conf = n_distinct / max(n_signals_total, 1)
        if conf > best_conf:
            best_conf = conf
            best_event = event
            best_signals_appear = appear_hits
            best_signals_disappear = disappear_hits

    if best_event is None:
        return LifeEventDetection(customer_id, False, None, 0.0, None, [], [], None,
                                  "Sin señales de transición.")

    new_seg = SEGMENT_FROM_EVENT.get(best_event)
    explanation_parts = []
    if best_signals_appear:
        explanation_parts.append(
            f"En las últimas {window} semanas aparecen categorías nuevas: "
            f"{', '.join(best_signals_appear)}."
        )
    if best_signals_disappear:
        explanation_parts.append(
            f"Han dejado de aparecer: {', '.join(best_signals_disappear)}."
        )
    if new_seg:
        explanation_parts.append(f"Sugerencia: tratar al hogar como '{new_seg}'.")
    explanation = " ".join(explanation_parts)

    return LifeEventDetection(
        customer_id=customer_id,
        detected=True,
        event_type=best_event,
        confidence=float(best_conf),
        week_detected=current_week,
        signals_appear=best_signals_appear,
        signals_disappear=best_signals_disappear,
        suggested_new_segment=new_seg,
        explanation=explanation,
    )


def evaluate_detector(tickets: pd.DataFrame, catalog: pd.DataFrame,
                      life_events_truth: pd.DataFrame, window: int = 3) -> dict:
    """Evalúa el detector contra la verdad (qué clientes realmente cambiaron).

    Métricas: precision, recall, F1, retraso medio (semanas) hasta detección.
    """
    truth_by_cid: dict[int, dict] = {
        int(r["customer_id"]): {"to": r["to"], "change_week": int(r["change_week"])}
        for _, r in life_events_truth.iterrows()
    }
    customer_ids = tickets["customer_id"].unique()
    n_weeks = int(tickets["week"].max())

    detections: dict[int, LifeEventDetection] = {}
    for cid in customer_ids:
        # Detectamos en cada semana >= window+1, nos quedamos con la primera positiva.
        for w in range(window + 1, n_weeks + 1):
            d = detect_life_event(int(cid), tickets, catalog, current_week=w, window=window)
            if d.detected and d.suggested_new_segment is not None:
                detections[int(cid)] = d
                break

    tp = fp = fn = 0
    delays: list[int] = []
    correct_segment = 0
    for cid in customer_ids:
        cid_i = int(cid)
        truth = truth_by_cid.get(cid_i)
        det = detections.get(cid_i)
        if truth and det:
            tp += 1
            delays.append(max(0, det.week_detected - truth["change_week"]))
            if det.suggested_new_segment == truth["to"]:
                correct_segment += 1
        elif truth and not det:
            fn += 1
        elif det and not truth:
            fp += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9) if (tp) else 0.0
    return {
        "n_truth": len(truth_by_cid),
        "n_detected": len(detections),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_delay_weeks": float(np.mean(delays)) if delays else 0.0,
        "segment_accuracy_on_tp": (correct_segment / tp) if tp else 0.0,
    }
