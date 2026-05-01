"""Carga el catálogo real Mercadona desde el dataset MIT de datania (HF).

Fuente: https://huggingface.co/datasets/datania/mercadona-catalog
Almacenado localmente en `02_research/mercadona-catalog-main/data/categories/*.json`.

Devuelve un DataFrame con la misma forma que el catálogo sintético, para que el
resto del pipeline (BM25, TF-IDF, GBDT, re-ranker personal) funcione sin cambios.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = (
    Path(__file__).resolve().parents[2]
    / "02_research" / "mercadona-catalog-main" / "data" / "categories"
)

# Marcas conocidas: lista no exhaustiva, suficiente para el prototipo.
KNOWN_BRANDS = [
    "Hacendado", "Bosque Verde", "Deliplus", "Compy", "Solán de Cabras",
    "Bezoya", "Coca-Cola", "Pepsi", "Aquarius", "Nestlé", "Danone",
    "Pascual", "Don Simón", "Estrella Galicia", "Mahou", "San Miguel",
    "Heineken", "Cruzcampo", "Schweppes", "Activia", "Asturiana",
    "Gallo", "Dia", "Carrefour", "Kellogg's", "Chocapic", "Nesquik",
    "Cola Cao", "Tulipán", "Flora", "Ariel", "Vanish", "Fairy",
    "Oral-B", "Colgate", "Sensodyne", "Dove", "Nivea", "L'Oréal",
    "Gillette", "Listerine", "Dodot", "Pampers", "Huggies",
    "El Pozo", "Campofrío", "Argal", "Navidul", "Joselito",
]

# Mapeo de tamaño/peso → bucket de formato.
def _format_bucket(unit_size: float | None, size_format: str | None,
                   total_units: int | None, is_pack: bool) -> str:
    if unit_size is None:
        return "mediano"
    sz = float(unit_size or 0)
    fmt = (size_format or "").lower()
    # Normaliza a unidades base
    if fmt == "kg" or fmt == "l":
        weight = sz
    elif fmt == "g" or fmt == "ml":
        weight = sz / 1000.0
    else:
        weight = sz
    if is_pack and total_units:
        weight *= max(int(total_units), 1)
    if weight <= 0.4:
        return "pequeño"
    if weight <= 1.0:
        return "mediano"
    if weight <= 2.5:
        return "grande"
    return "familiar"


def _extract_brand(display_name: str) -> str:
    name = display_name or ""
    for b in KNOWN_BRANDS:
        if b.lower() in name.lower():
            return b
    return "Otra"


def _normalize_category(name: str) -> str:
    """Normaliza el nombre de categoría a token de query simple."""
    name = (name or "").lower().strip()
    name = re.sub(r"[^\wáéíóúñ\s]", " ", name, flags=re.UNICODE)
    return re.sub(r"\s+", " ", name).strip()


def load_real_catalog(data_dir: Path = DEFAULT_DATA) -> pd.DataFrame:
    """Lee todos los `categories/<id>.json` y construye DataFrame de productos.

    Columnas: product_id (int sintético), real_id (str del API), name, category,
    category_path, brand, format, price, popularity_prior, dietary_tags.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Catálogo no encontrado en {data_dir}. "
            f"Descarga primero ejecutando 02_research/download_catalog.py"
        )
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for jf in sorted(data_dir.glob("*.json")):
        try:
            with jf.open(encoding="utf-8") as f:
                node = json.load(f)
        except Exception:
            continue
        top_cat_name = node.get("name", "")
        for sub in node.get("categories", []) or []:
            sub_name = sub.get("name", "")
            cat_path = f"{top_cat_name} > {sub_name}".strip(" >")
            for p in sub.get("products", []) or []:
                rid = str(p.get("id", ""))
                if not rid or rid in seen_ids or not p.get("published", True):
                    continue
                seen_ids.add(rid)
                pi = p.get("price_instructions", {}) or {}
                try:
                    price = float(pi.get("unit_price") or pi.get("bulk_price") or 0.0)
                except (TypeError, ValueError):
                    price = 0.0
                if price <= 0:
                    continue
                fmt = _format_bucket(
                    pi.get("unit_size"), pi.get("size_format"),
                    pi.get("total_units"), bool(pi.get("is_pack")),
                )
                name = p.get("display_name") or p.get("slug") or ""
                brand = _extract_brand(name)
                # categoría usable para búsqueda: la subcategoría
                cat_token = _normalize_category(sub_name) or _normalize_category(top_cat_name)
                rows.append({
                    "real_id": rid,
                    "name": name,
                    "category": cat_token,
                    "category_path": cat_path,
                    "brand": brand,
                    "format": fmt,
                    "price": price,
                    "popularity_prior": 0.5,  # sin telemetría: prior neutro
                })
    if not rows:
        raise RuntimeError("Catálogo vacío tras parsear; revisa el path de datos.")
    df = pd.DataFrame(rows).reset_index(drop=True)
    df["product_id"] = df.index  # ID secuencial para uso en el resto del pipeline
    df = _add_dietary_tags(df)
    return df[[
        "product_id", "real_id", "name", "category", "category_path",
        "brand", "format", "price", "popularity_prior", "dietary_tags",
    ]]


# Inferencia de etiquetas dietéticas a partir del nombre y categoría.
DIET_RULES = [
    ("sin_gluten", re.compile(r"\bsin\s+gluten\b|\bgluten\s*free\b", re.I)),
    ("sin_lactosa", re.compile(r"\bsin\s+lactosa\b", re.I)),
    ("vegano", re.compile(r"\bvegan(o|a)?\b|bebida\s+(de\s+)?(soja|avena|almendra|arroz|coco)|tofu|seitán", re.I)),
    ("vegetariano", re.compile(r"\bvegetal(es)?\b|\bveggie\b", re.I)),
    ("bio", re.compile(r"\b(bio|ecol[oó]gico|orgánico)\b", re.I)),
    ("infantil", re.compile(r"\b(infantil|bebé|niño|niños|junior|kids)\b|potitos?|continuación|crecimiento|talla\s*[1-9]\b", re.I)),
    ("light", re.compile(r"\b(light|0%|cero|desnatad[oa]|bajo en grasa)\b", re.I)),
]


def _add_dietary_tags(df: pd.DataFrame) -> pd.DataFrame:
    tags_col: list[list[str]] = []
    for _, row in df.iterrows():
        text = f"{row['name']} {row['category_path']}"
        tags = [tag for tag, rx in DIET_RULES if rx.search(text)]
        tags_col.append(tags)
    df = df.copy()
    df["dietary_tags"] = tags_col
    return df
