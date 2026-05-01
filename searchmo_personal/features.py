"""7 features de personalización aplicadas a los top-K del baseline.

Diseño: ninguna feature toca el ranker general. Si el cliente no tiene perfil,
todas valen 0 y el re-ranker es un pass-through.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "f_repeat_freq",       # 1. ¿comprado por el cliente? frecuencia normalizada
    "f_price_relative",    # 2. precio del producto / ticket medio del hogar
    "f_segment_match",     # 3. compatibilidad con tipo de hogar (categoría afín)
    "f_brand_match",       # 4. marca == marca preferida del cliente
    "f_format_match",      # 5. formato == formato preferido del cliente
    "f_history_sim",       # 6. similitud léxica con últimos N items comprados
    "f_seasonality",       # 7. ¿coincide con la cadencia personal de compra?
]

SEGMENT_AFFINITY_DEFAULT = {
    "unipersonal_joven": ["leche", "pan", "cereales", "pasta", "cafe", "yogur", "conserva"],
    "unipersonal_mayor": ["leche", "pan", "fruta", "yogur", "queso", "legumbre", "galletas"],
    "pareja": ["leche", "pan", "fruta", "yogur", "pasta", "queso", "aceite", "cafe"],
    "familia_menores": ["leche", "pan", "fruta", "yogur", "pasta", "cereales",
                        "panales", "comida_bebe", "galletas"],
    "dieta_especial": ["sin_gluten", "vegetal", "fruta", "legumbre", "yogur", "leche"],
}


@dataclass
class CustomerProfile:
    customer_id: int
    segment: str
    ticket_avg: float
    brand_pref: str
    format_pref: str
    repeat_freq: dict[int, float]            # product_id → freq normalizada [0,1]
    last_n_tokens: set[str]                  # últimos N items: tokens del nombre
    last_purchase_week: dict[int, int]       # product_id → última semana comprado


def _tokenize(text: str) -> set[str]:
    return {t for t in text.lower().replace("_", " ").split() if t}


def build_customer_profiles(customers: pd.DataFrame, tickets: pd.DataFrame,
                            catalog: pd.DataFrame, until_week: int,
                            last_n: int = 30) -> dict[int, CustomerProfile]:
    """Construye un perfil por cliente usando solo tickets ANTERIORES a `until_week`.

    Esto preserva walk-forward: las features personales no ven el futuro.
    """
    name_by_pid = catalog.set_index("product_id")["name"].to_dict()
    profiles: dict[int, CustomerProfile] = {}
    t = tickets[tickets["week"] < until_week]
    grouped = t.groupby("customer_id")
    for _, c in customers.iterrows():
        cid = int(c["customer_id"])
        try:
            tt = grouped.get_group(cid)
        except KeyError:
            tt = pd.DataFrame(columns=tickets.columns)
        # Frecuencia (qty acumulado por producto), normalizada
        freq_raw = tt.groupby("product_id")["qty"].sum().to_dict()
        max_freq = max(freq_raw.values(), default=1)
        repeat_freq = {pid: q / max(max_freq, 1) for pid, q in freq_raw.items()}
        # Últimas N compras: tokens de sus nombres
        if not tt.empty:
            tt_sorted = tt.sort_values("week")
            tail = tt_sorted.tail(last_n)
            tokens: set[str] = set()
            for pid in tail["product_id"]:
                tokens |= _tokenize(name_by_pid.get(int(pid), ""))
            last_week = tt_sorted.groupby("product_id")["week"].max().to_dict()
        else:
            tokens = set()
            last_week = {}
        profiles[cid] = CustomerProfile(
            customer_id=cid,
            segment=str(c["segment"]),
            ticket_avg=float(c["ticket_avg"]),
            brand_pref=str(c["brand_pref"]),
            format_pref=str(c["format_pref"]),
            repeat_freq=repeat_freq,
            last_n_tokens=tokens,
            last_purchase_week={int(k): int(v) for k, v in last_week.items()},
        )
    return profiles


def compute_personal_features(profile: CustomerProfile, catalog: pd.DataFrame,
                              candidate_ids: list[int], current_week: int) -> np.ndarray:
    """Devuelve matriz (len(candidates), 7) con las features personales."""
    rows = np.zeros((len(candidate_ids), len(FEATURE_NAMES)), dtype=np.float64)
    if not profile.repeat_freq and not profile.last_n_tokens:
        return rows  # perfil vacío → pass-through
    affinities = SEGMENT_AFFINITY_DEFAULT.get(profile.segment, [])
    cat_idx = catalog.set_index("product_id")
    for i, pid in enumerate(candidate_ids):
        try:
            row = cat_idx.loc[pid]
        except KeyError:
            continue
        # 1. Repeat frequency
        rows[i, 0] = profile.repeat_freq.get(pid, 0.0)
        # 2. Precio relativo
        rows[i, 1] = float(row["price"]) / max(profile.ticket_avg, 1.0)
        # 3. Segment-category match
        rows[i, 2] = 1.0 if row["category"] in affinities else 0.0
        # 4. Brand match
        rows[i, 3] = 1.0 if row["brand"] == profile.brand_pref else 0.0
        # 5. Format match
        rows[i, 4] = 1.0 if row["format"] == profile.format_pref else 0.0
        # 6. Similitud léxica con historial reciente (Jaccard simple)
        toks = _tokenize(str(row["name"]))
        if profile.last_n_tokens and toks:
            inter = len(toks & profile.last_n_tokens)
            union = len(toks | profile.last_n_tokens)
            rows[i, 5] = inter / max(union, 1)
        # 7. Estacionalidad personal: cuán reciente fue su última compra del producto
        last = profile.last_purchase_week.get(pid)
        if last is not None and current_week > last:
            gap = current_week - last
            rows[i, 6] = float(np.exp(-gap / 4.0))  # decae con el gap
    return rows
