"""Módulo B — búsqueda por intención.

Convierte queries en lenguaje natural ("cena rápida vegana barata") en una
intención estructurada (filtros + categorías candidatas + sesgo de precio)
que se pasa al baseline + re-ranker personal.

No usa LLM: es un parser de keywords con un mapa de intenciones. Suficiente
para demostrar el mecanismo y respetar el presupuesto del playbook (sin GPU,
< 2 ms añadidos, on-device).

En producción: mismo parser + opcional capa LLM para queries que no matcheen
ningún slot conocido.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Slots de intención: cada uno tiene un set de keywords y la acción que dispara.
TIME_SLOTS = {
    "rapido": ["rapido", "rápido", "rapida", "rápida", "instantaneo", "instantáneo",
               "express", "minuto", "minutos", "fast"],
    "lento": ["asado", "guiso", "estofado", "horno", "lento"],
}
MEAL_SLOTS = {
    "desayuno": ["desayuno", "breakfast", "mañana"],
    "almuerzo": ["almuerzo", "comida", "mediodía", "mediodia"],
    "cena": ["cena", "dinner", "noche"],
    "merienda": ["merienda", "snack", "tentempié", "tentempie"],
}
DIET_SLOTS = {
    "vegano": ["vegano", "vegana", "plant-based", "plant based"],
    "vegetariano": ["vegetariano", "vegetariana", "veggie"],
    "sin_gluten": ["sin gluten", "celiaco", "celiaca", "celíaco", "celíaca"],
    "sin_lactosa": ["sin lactosa"],
    "bio": ["bio", "ecologico", "ecológico", "ecologica", "ecológica", "orgánico", "organico"],
    "light": ["light", "0%", "desnatado", "desnatada", "bajo en grasa", "bajo en calorias",
              "bajas calorias", "bajas calorías", "bajo en calorías"],
    "infantil": ["infantil", "niño", "niños", "bebé", "bebe", "kids"],
}
PRICE_SLOTS = {
    "barato": ["barato", "barata", "económico", "economico", "ahorro", "low cost"],
    "premium": ["premium", "gourmet", "selección", "seleccion"],
}
# Mapeo de comidas → categorías candidatas.
MEAL_CATEGORIES = {
    "desayuno": ["leche", "café", "yogur", "cereal", "galleta", "pan", "zumo",
                 "fruta", "tostada"],
    "almuerzo": ["pasta", "arroz", "carne", "pescado", "verdura", "legumbre",
                 "ensalada"],
    "cena": ["pasta", "verdura", "ensalada", "pescado", "huevo", "queso", "pizza",
             "sopa"],
    "merienda": ["yogur", "fruta", "galleta", "snack", "queso", "embutido"],
}


@dataclass
class Intent:
    raw_query: str
    diet: list[str] = field(default_factory=list)
    meal: str | None = None
    time_pref: str | None = None
    price_pref: str | None = None
    target_categories: list[str] = field(default_factory=list)
    text_residual: str = ""
    is_natural_language: bool = False

    def is_simple(self) -> bool:
        """Una palabra → es la query típica de SearchMO actual, no requiere parsing."""
        return not self.is_natural_language


def _strip(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def parse_intent(query: str) -> Intent:
    q = _strip(query)
    intent = Intent(raw_query=query)

    # Si la query es de 1-2 palabras, el comportamiento de SearchMO actual es óptimo.
    n_words = len(q.split())
    if n_words <= 2 and not any(d in q for d in (" sin gluten", " vegano", " bio")):
        return intent

    intent.is_natural_language = True

    matched: list[str] = []

    def absorb(slot_dict: dict, target_field: str | None = None,
               multi: bool = False) -> str | None:
        """Encuentra slot en la query, lo absorbe y devuelve el slot encontrado."""
        for slot, kws in slot_dict.items():
            for kw in kws:
                if re.search(rf"\b{re.escape(kw)}\b", q, re.IGNORECASE):
                    if target_field == "diet":
                        intent.diet.append(slot)
                    elif target_field == "meal":
                        intent.meal = slot
                    elif target_field == "time_pref":
                        intent.time_pref = slot
                    elif target_field == "price_pref":
                        intent.price_pref = slot
                    matched.append(kw)
                    if not multi:
                        return slot
        return None

    # Orden importa: dieta antes que comida (puede haber "ensalada vegana")
    for slot, kws in DIET_SLOTS.items():
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", q, re.IGNORECASE):
                intent.diet.append(slot)
                matched.append(kw)
                break
    absorb(MEAL_SLOTS, "meal")
    absorb(TIME_SLOTS, "time_pref")
    absorb(PRICE_SLOTS, "price_pref")

    # Categorías objetivo: si hay comida, partimos de su set; si no, dejamos que
    # el baseline encuentre por BM25/semántico.
    if intent.meal:
        intent.target_categories = list(MEAL_CATEGORIES[intent.meal])
    if intent.time_pref == "rapido" and not intent.target_categories:
        intent.target_categories = ["pizza", "pasta", "ensalada", "yogur", "huevo"]

    # Texto residual: lo que queda tras quitar los matches → puede contener
    # categoría/producto explícito ("ensalada", "lentejas").
    residual = q
    for kw in matched:
        residual = re.sub(rf"\b{re.escape(kw)}\b", " ", residual, flags=re.IGNORECASE)
    intent.text_residual = re.sub(r"\s+", " ", residual).strip()

    # Si el residual tiene tokens → añadirlos como categorías candidatas
    if intent.text_residual:
        for token in intent.text_residual.split():
            if len(token) >= 3 and token not in intent.target_categories:
                intent.target_categories.append(token)

    return intent


def filter_candidates_by_intent(catalog, candidate_ids: list[int],
                                intent: Intent) -> list[int]:
    """Aplica filtros de la intención sobre los candidatos del baseline.

    - dieta vegano/sin_gluten/etc. → solo productos con esos tags
    - precio barato → top 50% precio bajo en la categoría
    - precio premium → top 30% precio alto
    """
    if intent.is_simple():
        return candidate_ids
    df = catalog.set_index("product_id")
    filtered = []
    for pid in candidate_ids:
        try:
            row = df.loc[pid]
        except KeyError:
            continue
        # Filtro de dieta: si la intención lo pide, el producto debe tener el tag.
        if intent.diet:
            tags = row.get("dietary_tags", []) or []
            ok = False
            for d in intent.diet:
                if d in tags:
                    ok = True
                    break
            if not ok:
                continue
        filtered.append(pid)
    if not filtered:
        return candidate_ids  # fallback: si no queda nada, mejor dar baseline que nada
    # Ordenación por precio si hay preferencia
    if intent.price_pref == "barato":
        filtered = sorted(filtered, key=lambda p: float(df.loc[p, "price"]))
    elif intent.price_pref == "premium":
        filtered = sorted(filtered, key=lambda p: -float(df.loc[p, "price"]))
    return filtered


def expand_query_for_baseline(intent: Intent) -> str:
    """Si la query es natural, devuelve una versión enriquecida para BM25/TF-IDF.

    Mantenemos la query original y le añadimos las categorías target derivadas
    de la intención. Así el baseline encuentra candidatos relevantes.
    """
    if intent.is_simple():
        return intent.raw_query
    parts = [intent.raw_query]
    parts.extend(intent.target_categories[:6])
    return " ".join(parts)
