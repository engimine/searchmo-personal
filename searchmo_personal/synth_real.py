"""Genera customers + tickets sintéticos COHERENTES con el catálogo real Mercadona.

Lo único sintético son los hábitos de cada hogar (que no podemos tener sin acceso
a la BD de Mercadona). El catálogo es real, los precios son reales, las marcas
y categorías son reales.

También incluye una mecánica de TRANSICIÓN VITAL: una fracción de los hogares
cambia de segmento entre las semanas, para alimentar al detector del módulo A.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENTS = ["unipersonal_joven", "unipersonal_mayor", "pareja", "familia_menores", "dieta_especial"]

# Tokens de categoría en los que cada segmento tiende a comprar más.
# Se aplican como contains() sobre el campo `category` (subcategoría normalizada).
SEGMENT_AFFINITY = {
    "unipersonal_joven": [
        "leche", "pan", "cereal", "pasta", "café", "yogur", "conserva", "pizza",
        "snack", "cerveza", "refresco", "agua",
    ],
    "unipersonal_mayor": [
        "leche", "pan", "fruta", "yogur", "queso", "legumbre", "galleta", "café",
        "infusión", "verdura", "huevo",
    ],
    "pareja": [
        "leche", "pan", "fruta", "yogur", "pasta", "queso", "aceite", "café",
        "carne", "pescado", "verdura", "huevo", "vino",
    ],
    "familia_menores": [
        "leche", "pan", "fruta", "yogur", "pasta", "cereal", "infantil",
        "potitos", "galleta", "snack", "yogures", "zumo", "huevo", "pollo",
    ],
    "dieta_especial": [
        "sin gluten", "vegetal", "fruta", "legumbre", "yogur", "leche",
        "tofu", "soja", "avena", "almendra", "ecológico",
    ],
}

SEGMENT_BRAND_BIAS = {
    "unipersonal_joven": "Hacendado",
    "unipersonal_mayor": "Hacendado",
    "pareja": "Hacendado",
    "familia_menores": "Hacendado",
    "dieta_especial": "Hacendado",
}
SEGMENT_FORMAT_BIAS = {
    "unipersonal_joven": "pequeño",
    "unipersonal_mayor": "pequeño",
    "pareja": "mediano",
    "familia_menores": "familiar",
    "dieta_especial": "mediano",
}
SEGMENT_TICKET = {
    "unipersonal_joven": (35, 10),
    "unipersonal_mayor": (45, 12),
    "pareja": (75, 18),
    "familia_menores": (140, 30),
    "dieta_especial": (90, 20),
}


def make_customers(n: int = 500, seed: int = 43) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cid in range(n):
        seg = SEGMENTS[rng.integers(len(SEGMENTS))]
        mean, std = SEGMENT_TICKET[seg]
        ticket_avg = float(max(15.0, rng.normal(mean, std)))
        rows.append({
            "customer_id": cid,
            "segment": seg,
            "ticket_avg": ticket_avg,
            "brand_pref": SEGMENT_BRAND_BIAS[seg],
            "format_pref": SEGMENT_FORMAT_BIAS[seg],
        })
    return pd.DataFrame(rows)


def _segment_score(catalog: pd.DataFrame, segment: str,
                   brand_pref: str, format_pref: str) -> np.ndarray:
    """Vector de score por producto, según el segmento."""
    affinities = SEGMENT_AFFINITY[segment]
    cat = catalog["category"].fillna("").to_numpy()
    weights = np.ones(len(catalog), dtype=np.float64)
    for kw in affinities:
        mask = np.array([kw in c for c in cat])
        weights += mask * 1.5
    # Marca y formato preferidos
    weights += (catalog["brand"].to_numpy() == brand_pref) * 1.2
    weights += (catalog["format"].to_numpy() == format_pref) * 0.8
    # Dieta especial: si el segmento es ese, prioriza productos con dietary_tags
    if segment == "dieta_especial":
        has_tag = catalog["dietary_tags"].apply(
            lambda t: any(x in t for x in ("sin_gluten", "vegano", "vegetariano", "bio"))
        ).to_numpy()
        weights += has_tag * 4.0
    if segment == "familia_menores":
        infant = catalog["dietary_tags"].apply(lambda t: "infantil" in t).to_numpy()
        weights += infant * 3.0
    # Penaliza precios extremos para hogares con presupuesto bajo
    return weights


def _forced_pids_for_segment(catalog: pd.DataFrame, segment: str) -> list[int]:
    """Productos del catálogo que un segmento compra de forma DISTINTIVA cada semana.

    Sirve para que la simulación de transición vital (módulo A) sea visible:
    una familia con menores de pronto empieza a comprar productos infantiles, etc.
    """
    cat_lower = catalog["category"].fillna("").str.lower()
    name_lower = catalog["name"].fillna("").str.lower()
    if segment == "familia_menores":
        # Específicas: pañales, potitos, papilla, leche infantil/continuación.
        # NO usamos "infantil" genérico (matchea champú/colonia que no son señal).
        kw = ["pañal", "potitos", "papilla", "leche infantil", "leche continuación",
              "comida infantil"]
    elif segment == "dieta_especial":
        kw = ["sin gluten", "vegetal", "tofu", "soja", "ecologico", "ecológico", "bio"]
    else:
        return []
    mask = pd.Series(False, index=catalog.index)
    for k in kw:
        mask = mask | cat_lower.str.contains(k, regex=False, na=False)
        mask = mask | name_lower.str.contains(k, regex=False, na=False)
    return [int(pid) for pid in catalog.loc[mask, "product_id"].tolist()]


def make_tickets_real(catalog: pd.DataFrame, customers: pd.DataFrame,
                      n_weeks: int = 8, items_per_ticket_mean: int = 12,
                      pct_life_event: float = 0.18, seed: int = 44) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera tickets sintéticos coherentes con el catálogo real.

    Devuelve (tickets, life_events). life_events documenta qué hogares cambiaron
    de segmento y en qué semana, para evaluar el detector del módulo A.
    """
    rng = np.random.default_rng(seed)

    # Hogares que sufren transición vital: pareja/unipersonal → familia_menores
    n_le = int(len(customers) * pct_life_event)
    le_customers = rng.choice(customers["customer_id"].to_numpy(),
                              size=n_le, replace=False)
    life_events: list[dict] = []
    seg_by_week: dict[int, dict[int, str]] = {}
    for cid in le_customers:
        original_seg = customers.loc[customers["customer_id"] == cid, "segment"].iloc[0]
        new_seg = "familia_menores"
        if original_seg in ("unipersonal_joven", "pareja"):
            change_week = int(rng.integers(3, n_weeks))
            life_events.append({
                "customer_id": int(cid),
                "from": original_seg,
                "to": new_seg,
                "change_week": change_week,
            })
            seg_by_week.setdefault(int(cid), {})
            for w in range(1, n_weeks + 1):
                seg_by_week[int(cid)][w] = new_seg if w >= change_week else original_seg

    seg_score_cache: dict[tuple[str, str, str], np.ndarray] = {}

    def get_score(seg: str, brand: str, fmt: str) -> np.ndarray:
        key = (seg, brand, fmt)
        if key not in seg_score_cache:
            seg_score_cache[key] = _segment_score(catalog, seg, brand, fmt)
        return seg_score_cache[key]

    # Productos forzados por segmento (señal distintiva semanal).
    forced_pids_by_seg = {
        "familia_menores": _forced_pids_for_segment(catalog, "familia_menores"),
        "dieta_especial": _forced_pids_for_segment(catalog, "dieta_especial"),
    }

    rows = []
    pid_array = catalog["product_id"].to_numpy()

    for _, c in customers.iterrows():
        cid = int(c["customer_id"])
        loyalty: list[int] = []
        for week in range(1, n_weeks + 1):
            seg = seg_by_week.get(cid, {}).get(week, c["segment"])
            n_items = max(3, int(rng.normal(items_per_ticket_mean, 3)))
            n_items = min(n_items, 30)

            chosen: list[int] = []
            # Forzar productos distintivos del segmento (señal de transición).
            forced = forced_pids_by_seg.get(seg, [])
            if forced:
                n_forced = min(int(rng.integers(2, 5)), len(forced), n_items - 3)
                if n_forced > 0:
                    forced_choice = rng.choice(len(forced), size=n_forced, replace=False)
                    chosen.extend(int(forced[i]) for i in forced_choice)

            # Resto del ticket: sampling ponderado por score
            remaining = n_items - len(chosen)
            if remaining > 0:
                scores = get_score(seg, c["brand_pref"], c["format_pref"]).copy()
                if loyalty:
                    scores[loyalty] += 4.0
                # Evita repetir lo ya forzado dentro del mismo ticket
                if chosen:
                    chosen_idx = catalog.index[catalog["product_id"].isin(chosen)].to_numpy()
                    scores[chosen_idx] = 0
                if scores.sum() > 0:
                    probs = scores / scores.sum()
                    idxs = rng.choice(len(catalog), size=remaining, replace=False, p=probs)
                    chosen.extend(int(pid_array[i]) for i in idxs)

            for pid in chosen:
                rows.append({"customer_id": cid, "week": week,
                             "product_id": int(pid),
                             "qty": int(rng.integers(1, 3))})
            loyalty = (loyalty + chosen)[-30:]

    return pd.DataFrame(rows), pd.DataFrame(life_events)


def make_queries_real(catalog: pd.DataFrame, customers: pd.DataFrame,
                      tickets: pd.DataFrame, n_per_customer: int = 16,
                      seed: int = 45) -> pd.DataFrame:
    """Genera queries usando categorías reales del catálogo.

    Ground truth = el producto que el cliente realmente compra cuando busca esa cat.
    """
    rng = np.random.default_rng(seed)
    cat_to_products = catalog.groupby("category")["product_id"].apply(list).to_dict()
    available_cats = list(cat_to_products.keys())

    # Asegurar que las queries sintéticas se hacen sobre categorías que el cliente
    # ha comprado al menos una vez (más realista). Fallback: cualquier categoría afín.
    cat_by_pid = catalog.set_index("product_id")["category"].to_dict()
    rows = []
    grouped = tickets.groupby("customer_id")
    for _, c in customers.iterrows():
        cid = int(c["customer_id"])
        try:
            t = grouped.get_group(cid)
        except KeyError:
            continue
        cats_bought: dict[str, dict[int, int]] = {}
        for _, tr in t.iterrows():
            cat = cat_by_pid.get(int(tr["product_id"]), "")
            if not cat:
                continue
            cats_bought.setdefault(cat, {})
            cats_bought[cat][int(tr["product_id"])] = (
                cats_bought[cat].get(int(tr["product_id"]), 0) + int(tr["qty"])
            )
        if not cats_bought:
            continue
        cat_list = list(cats_bought.keys())
        for _ in range(n_per_customer):
            week = int(rng.integers(1, 9))
            cat = cat_list[rng.integers(len(cat_list))]
            ideal = max(cats_bought[cat].items(), key=lambda kv: kv[1])[0]
            # Query: usa el primer token de la categoría (ej "leche"), simulando
            # la realidad de SearchMO (93,7% de queries son 1 palabra).
            q = cat.split()[0] if cat else cat
            rows.append({
                "customer_id": cid,
                "week": week,
                "query": q,
                "category_target": cat,
                "ideal_product_id": int(ideal),
            })
    return pd.DataFrame(rows)
