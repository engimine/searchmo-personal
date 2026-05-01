"""Generador de datos sintéticos con dinámicas de grocery realistas.

Modela tres patrones documentados en la literatura (Walmart Grocery 2016,
PIF, Next Basket Reality Check 2021): lealtad, repeat-purchase, y
compatibilidad por tipo de hogar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    ("leche", ["entera", "semidesnatada", "desnatada", "sin_lactosa"]),
    ("pan", ["barra", "molde_blanco", "molde_integral", "rustico"]),
    ("yogur", ["natural", "fresa", "griego", "bifidus"]),
    ("fruta", ["manzana", "platano", "naranja", "fresa"]),
    ("arroz", ["blanco", "integral", "vaporizado"]),
    ("aceite", ["oliva_vex", "oliva_suave", "girasol"]),
    ("pasta", ["espagueti", "macarrones", "tallarines"]),
    ("queso", ["fresco", "manchego", "lonchas"]),
    ("cafe", ["molido", "capsula", "soluble"]),
    ("cereales", ["copos_maiz", "muesli", "infantiles"]),
    ("legumbre", ["lentejas", "garbanzos", "alubias"]),
    ("agua", ["mineral", "gas"]),
    ("galletas", ["maria", "chocolate", "integrales"]),
    ("limpieza", ["lavavajillas", "detergente", "lejia"]),
    ("higiene", ["champu", "gel_ducha", "pasta_dientes"]),
    ("panales", ["talla_3", "talla_4", "talla_5"]),
    ("comida_bebe", ["potitos_fruta", "potitos_carne", "leche_continuacion"]),
    ("sin_gluten", ["pan_sg", "pasta_sg", "galletas_sg"]),
    ("vegetal", ["bebida_avena", "tofu", "hamburguesa_vegetal"]),
    ("conserva", ["atun", "tomate", "maiz"]),
]
BRANDS = ["Hacendado", "MarcaA", "MarcaB", "MarcaPremium", "MarcaEcono"]
FORMATS = ["pequeño", "mediano", "grande", "familiar"]
SEGMENTS = ["unipersonal_joven", "unipersonal_mayor", "pareja", "familia_menores", "dieta_especial"]

# Categorías que cada segmento compra con frecuencia (señal de "compatibilidad").
SEGMENT_AFFINITY = {
    "unipersonal_joven": ["leche", "pan", "cereales", "pasta", "cafe", "yogur", "conserva"],
    "unipersonal_mayor": ["leche", "pan", "fruta", "yogur", "queso", "legumbre", "galletas"],
    "pareja": ["leche", "pan", "fruta", "yogur", "pasta", "queso", "aceite", "cafe"],
    "familia_menores": ["leche", "pan", "fruta", "yogur", "pasta", "cereales", "panales", "comida_bebe", "galletas"],
    "dieta_especial": ["sin_gluten", "vegetal", "fruta", "legumbre", "yogur", "leche"],
}
# Marca preferida por segmento (señal de "lealtad").
SEGMENT_BRAND_BIAS = {
    "unipersonal_joven": "MarcaEcono",
    "unipersonal_mayor": "Hacendado",
    "pareja": "Hacendado",
    "familia_menores": "Hacendado",
    "dieta_especial": "MarcaPremium",
}
# Formato preferido por segmento.
SEGMENT_FORMAT_BIAS = {
    "unipersonal_joven": "pequeño",
    "unipersonal_mayor": "pequeño",
    "pareja": "mediano",
    "familia_menores": "familiar",
    "dieta_especial": "mediano",
}
# Ticket medio (€) por segmento.
SEGMENT_TICKET = {
    "unipersonal_joven": (35, 10),
    "unipersonal_mayor": (45, 12),
    "pareja": (75, 18),
    "familia_menores": (140, 30),
    "dieta_especial": (90, 20),
}


def make_catalog(n_products: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    pid = 0
    while len(rows) < n_products:
        cat, variants = CATEGORIES[rng.integers(len(CATEGORIES))]
        variant = variants[rng.integers(len(variants))]
        brand = BRANDS[rng.integers(len(BRANDS))]
        fmt = FORMATS[rng.integers(len(FORMATS))]
        price = float(np.round(rng.gamma(2.0, 1.8) + 0.5, 2))
        popularity_prior = float(rng.beta(2, 5))
        name = f"{cat} {variant} {brand} {fmt}"
        rows.append({
            "product_id": pid,
            "name": name,
            "category": cat,
            "variant": variant,
            "brand": brand,
            "format": fmt,
            "price": price,
            "popularity_prior": popularity_prior,
        })
        pid += 1
    df = pd.DataFrame(rows).head(n_products).reset_index(drop=True)
    df["product_id"] = df.index
    return df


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


def _pick_product(catalog: pd.DataFrame, segment: str, brand_pref: str, format_pref: str,
                  rng: np.random.Generator, loyalty_tail: list[int] | None = None) -> int:
    """Elige un producto coherente con segmento + preferencias + lealtad histórica."""
    affinities = SEGMENT_AFFINITY[segment]
    eligible = catalog[catalog["category"].isin(affinities)]
    if eligible.empty:
        eligible = catalog
    weights = np.ones(len(eligible))
    weights += eligible["brand"].eq(brand_pref).to_numpy() * 2.0
    weights += eligible["format"].eq(format_pref).to_numpy() * 1.0
    weights += eligible["popularity_prior"].to_numpy() * 0.5
    if loyalty_tail:
        loyal_mask = eligible["product_id"].isin(loyalty_tail).to_numpy()
        weights += loyal_mask * 4.0  # repeat-purchase strong
    p = weights / weights.sum()
    idx = rng.choice(len(eligible), p=p)
    return int(eligible.iloc[idx]["product_id"])


def make_tickets(catalog: pd.DataFrame, customers: pd.DataFrame, n_weeks: int = 8,
                 items_per_ticket_mean: int = 12, seed: int = 44) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, c in customers.iterrows():
        loyalty: list[int] = []
        for week in range(1, n_weeks + 1):
            n_items = max(3, int(rng.normal(items_per_ticket_mean, 3)))
            chosen = []
            for _ in range(n_items):
                pid = _pick_product(catalog, c["segment"], c["brand_pref"], c["format_pref"],
                                    rng, loyalty_tail=loyalty)
                chosen.append(pid)
            for pid in chosen:
                rows.append({"customer_id": int(c["customer_id"]), "week": week,
                             "product_id": pid, "qty": int(rng.integers(1, 3))})
            # Actualiza cola de lealtad: los productos comprados en semanas recientes
            loyalty = (loyalty + chosen)[-30:]
    return pd.DataFrame(rows)


def make_queries(catalog: pd.DataFrame, customers: pd.DataFrame, tickets: pd.DataFrame,
                 n_per_customer: int = 16, seed: int = 45) -> pd.DataFrame:
    """Genera queries con ground-truth personalizado.

    El producto "ideal" es el que ese cliente realmente compra cuando busca esa categoría,
    derivado del histórico. Si nunca compró en la categoría, fallback al producto top
    del segmento.
    """
    rng = np.random.default_rng(seed)
    cat_to_products = catalog.groupby("category")["product_id"].apply(list).to_dict()
    rows = []
    tickets_by_customer = tickets.groupby("customer_id")
    for _, c in customers.iterrows():
        cid = int(c["customer_id"])
        try:
            t = tickets_by_customer.get_group(cid)
        except KeyError:
            continue
        # Frecuencia de compra del cliente por producto
        freq = t.groupby("product_id")["qty"].sum().to_dict()
        # Frecuencia por categoría
        prods_with_cat = catalog.set_index("product_id")["category"].to_dict()
        cat_freq: dict[str, dict[int, int]] = {}
        for pid, q in freq.items():
            cat = prods_with_cat[pid]
            cat_freq.setdefault(cat, {})[pid] = cat_freq.get(cat, {}).get(pid, 0) + int(q)

        affinities = SEGMENT_AFFINITY[c["segment"]]
        for q_idx in range(n_per_customer):
            week = int(rng.integers(1, 9))  # 1..8
            cat = affinities[rng.integers(len(affinities))]
            # Ground truth = producto más comprado por el cliente en esa categoría
            if cat in cat_freq and cat_freq[cat]:
                ideal = max(cat_freq[cat].items(), key=lambda kv: kv[1])[0]
            else:
                ideal = int(rng.choice(cat_to_products.get(cat, list(catalog["product_id"]))))
            rows.append({
                "customer_id": cid,
                "week": week,
                "query": cat,
                "ideal_product_id": ideal,
            })
    return pd.DataFrame(rows)
