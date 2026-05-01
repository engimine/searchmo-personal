"""Skill chef — sugerencia de menú semanal saludable usando productos del catálogo.

Estilo: alta cocina saludable de proximidad española. Inspirado en chefs 3
estrellas Michelin (sin endorsement nominal). El criterio gastronómico está
en `data/chef_menus.json`; aquí se enchufa con el catálogo real para producir
una propuesta concreta (productos específicos, precio total).

NO se usa LLM. Es matching simple + filtro por compatibilidad con health_profile.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .health import HealthProfile

DATA_DIR = Path(__file__).parent / "data"
MENUS_PATH = DATA_DIR / "chef_menus.json"


def load_chef_menus() -> dict:
    with MENUS_PATH.open(encoding="utf-8") as f:
        return json.load(f)


@dataclass
class DinnerSuggestion:
    day: str
    name: str
    technique: str
    kcal_aprox: int
    tiempo_min: int
    products: list[dict]                # cada uno: {ingredient, product_id, name, price}
    total_price: float
    compatibility_notes: list[str] = field(default_factory=list)
    skipped_reason: str | None = None


def _is_dinner_compatible(dinner: dict, hp: HealthProfile) -> tuple[bool, str | None]:
    """¿La cena base es compatible con el perfil? (sin mirar productos todavía)."""
    if not hp.is_active():
        return True, None
    # Dieta vegana/vegetariana
    if hp.diet:
        if hp.diet == "vegano" and "vegano" not in dinner.get("compatible_diets", []):
            return False, "no es vegana"
        if hp.diet == "vegetariano" and not (
            "vegetariano" in dinner.get("compatible_diets", [])
            or "vegano" in dinner.get("compatible_diets", [])
        ):
            return False, "no es vegetariana"
    # Alergeno presente en la receta
    incompat = set(dinner.get("incompatible_allergens", []))
    for allergen in hp.allergens:
        if allergen in incompat:
            return False, f"contiene {allergen}"
    # La receta es OK aunque no esté en compatible_conditions; eso es promote, no exclude.
    return True, None


# Categorías o tokens a EXCLUIR SIEMPRE del matching del chef.
# Sin esta blacklist, "salmón" hace match con "comida para gatos sabor salmón".
CHEF_BLACKLIST_TOKENS = (
    "mascot", "gato", "gatos", "perro", "perros", "felin", "canin", "pienso",
    "papilla", "potito", "potitos", "comida infantil", "leche continuac",
    "leche infantil", "cereales infantil", "tarrito",
    "cerveza", "vino", "alcohol", "licor", "whisky", "whiskey", "ron ", "ginebra",
    "vermut", "cava", "champan", "champagne", "brandy", "vodka", "tequila", "sidra",
    "chicle", "caramelo", "chuche", "gomin", "regaliz", "nube ",
    "bolleria", "magdalena", "donut", "croissant", "napolitana", "sobao",
    "snack", "cortezas", "kiko", "gusanito", "patatas frita",
    "salsa para gato", "salsa para perro", "comida humeda gato",
    "para perros", "para gatos", "felino", "canino",
)

# Categorías esperadas por ingrediente. Si la categoría del producto no contiene
# ninguno de estos tokens, no es un match válido.
INGREDIENT_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "calabaza":           ["verdura", "hortali", "calabaza"],
    "puerro":             ["verdura", "hortali", "puerro"],
    "jengibre":           ["especi", "condiment", "jengibre", "hierba"],
    "aceite oliva":       ["aceite"],
    "aceite":             ["aceite"],
    "pipas calabaza":     ["frutos secos", "semilla", "pipa"],
    "merluza":            ["pescado", "merluza"],
    "calabacín":          ["verdura", "hortali", "calabac"],
    "calabacin":          ["verdura", "hortali", "calabac"],
    "zanahoria":          ["verdura", "hortali", "zanahoria"],
    "limón":              ["fruta", "citric", "limon"],
    "limon":              ["fruta", "citric", "limon"],
    "quinoa":             ["arroz", "cereal", "quinoa", "grano"],
    "pollo":              ["carne", "pollo", "ave", "pavo"],
    "aguacate":           ["fruta", "verdura", "aguacate"],
    "tomate":             ["verdura", "hortali", "tomate"],
    "rúcula":             ["verdura", "hortali", "ensalada", "rucula"],
    "rucula":             ["verdura", "hortali", "ensalada", "rucula"],
    "lentejas":           ["legumbre", "lentej"],
    "pimentón":           ["especi", "condiment", "pimenton"],
    "pimenton":           ["especi", "condiment", "pimenton"],
    "salmón":             ["pescado", "salmon"],
    "salmon":             ["pescado", "salmon"],
    "espárragos verdes":  ["verdura", "hortali", "esparrago"],
    "espárragos":         ["verdura", "hortali", "esparrago"],
    "esparragos":         ["verdura", "hortali", "esparrago"],
    "patata":             ["verdura", "hortali", "patata"],
    "eneldo":             ["especi", "condiment", "hierba"],
    "huevo":              ["huevo"],
    "espinaca":           ["verdura", "hortali", "espinaca", "ultracongel"],
    "pan integral":       ["pan", "panader", "panadería", "panaderia", "molde"],
    "garbanzos":          ["legumbre", "garbanzo"],
    "atún":               ["pescado", "conserva", "atun"],
    "atun":               ["pescado", "conserva", "atun"],
    "pimiento":           ["verdura", "hortali", "pimiento"],
    "cebolla":            ["verdura", "hortali", "cebolla"],
    "vinagre":            ["vinagre", "condiment"],
}


# Tokens en el NOMBRE que descalifican el producto para cualquier ingrediente
# (cosas raras, derivados, partes de carne extrañas, esencias, colorantes…).
SUSPICIOUS_NAME_TOKENS = (
    # Casquería / sub-productos cárnicos
    "carcasa", "espinazo", "casqueria", "casquería",
    "menudillo", "menudo", "mollejas", "callos",
    "higado", "hígado", "higados", "hígados",
    "corazon", "corazón", "corazones",
    "rinon", "riñon", "riñones", "rinones",
    "morcilla", "sangre", "criadilla", "asadura",
    "alita", "alitas",
    "patas de", "pata de pollo", "pies de cerdo",
    "manitas", "rabo de", "oreja de",
    # Aditivos y derivados
    "colorante", "esencia", "extracto", "aroma artif",
    "ovoproducto", "concentrado", "preparado para",
    "saborizante", "edulcorante artif",
    # Huevo "raro"
    "claras de huevo l", "claras pasteur",
    "esponjas para huevo",
    # Limón / té / aromáticos: no queremos infusión cuando buscamos fruta
    "saquito", "infusión",
    # Decoración / kits
    "decoración", "decorativ", "para tarta",
    "kit ", "set ",
)


def _plural_singular_variants(token: str) -> list[str]:
    """Devuelve variantes plural y singular de un token simple."""
    t = token.lower()
    variants = {t}
    if t.endswith("es") and len(t) > 4:
        variants.add(t[:-2])
    if t.endswith("s") and len(t) > 3:
        variants.add(t[:-1])
    if not t.endswith("s") and len(t) > 3:
        variants.add(t + "s")
    if not t.endswith("es") and not t.endswith("s") and len(t) > 3:
        variants.add(t + "es")
    return list(variants)


def _is_blacklisted(category_path: str, name: str) -> bool:
    cp = (category_path or "").lower()
    nm = (name or "").lower()
    for tok in CHEF_BLACKLIST_TOKENS:
        if tok in cp or tok in nm:
            return True
    return False


def _is_suspicious_name(name: str) -> bool:
    nm = (name or "").lower()
    return any(tok in nm for tok in SUSPICIOUS_NAME_TOKENS)


def _categories_match_ingredient(category_path: str, category: str,
                                  ingredient: str) -> bool:
    """¿La categoría del producto encaja con el ingrediente buscado?"""
    cp = (category_path or "").lower()
    cat = (category or "").lower()
    kws = INGREDIENT_CATEGORY_KEYWORDS.get(ingredient.lower())
    if not kws:
        return ingredient.lower() in cp or ingredient.lower() in cat
    for kw in kws:
        if kw in cp or kw in cat:
            return True
    return False


def _score_match(name: str, ingredient: str) -> int:
    """Tier 3 = ingrediente entero como palabra; tier 2 = primary token (o variante
    plural/singular) como palabra; tier 1 = substring. -1 = nombre sospechoso."""
    nm = (name or "").lower()
    if _is_suspicious_name(nm):
        return -1
    ing = ingredient.lower().strip()
    primary = ing.split()[-1]
    # Tier 3: ingrediente entero como palabra
    if re.search(rf"\b{re.escape(ing)}\b", nm):
        return 3
    # Tier 2: primary token o variante plural/singular como palabra
    for variant in _plural_singular_variants(primary):
        if re.search(rf"\b{re.escape(variant)}\b", nm):
            return 2
    # Tier 1: substring
    if primary in nm:
        return 1
    for variant in _plural_singular_variants(primary):
        if variant in nm:
            return 1
    return 0


def _ensure_chef_index(catalog: pd.DataFrame) -> pd.DataFrame:
    """Anota columnas en minúsculas y máscaras de blacklist/sospechoso una sola
    vez para reutilizarlas en cada matching de ingrediente.

    Mutación in-place protegida: solo escribe si la columna no existe ya.
    """
    if "_chef_name_lower" in catalog.columns:
        return catalog
    name_lower = catalog["name"].fillna("").astype(str).str.lower()
    cp_lower = catalog.get("category_path", pd.Series([""] * len(catalog))).fillna("").astype(str).str.lower()
    cat_lower = catalog["category"].fillna("").astype(str).str.lower()

    # Blacklist global: cualquier token aparece en category_path o name
    blacklist_re = "|".join(re.escape(t) for t in CHEF_BLACKLIST_TOKENS)
    is_blacklisted = name_lower.str.contains(blacklist_re, regex=True, na=False) | \
                     cp_lower.str.contains(blacklist_re, regex=True, na=False)

    # Sospechoso (descarte por nombre)
    suspicious_re = "|".join(re.escape(t) for t in SUSPICIOUS_NAME_TOKENS)
    is_suspicious = name_lower.str.contains(suspicious_re, regex=True, na=False)

    catalog = catalog.copy()
    catalog["_chef_name_lower"] = name_lower.values
    catalog["_chef_cp_lower"] = cp_lower.values
    catalog["_chef_cat_lower"] = cat_lower.values
    catalog["_chef_blacklisted"] = is_blacklisted.values
    catalog["_chef_suspicious"] = is_suspicious.values
    return catalog


def _match_ingredient_to_products(
    ingredient: str, catalog: pd.DataFrame, n: int = 1, hp: HealthProfile | None = None,
) -> list[int]:
    """Busca el mejor producto para un ingrediente — vectorizado.

    Pipeline:
      1. Blacklist global (mascotas, alcohol, chicles, papillas, snacks dulces…).
      2. Whitelist por categoría coherente (pimentón → especia/condimento, no colorante).
      3. Score de match por nombre (tier 3>2>1, descarte si nombre sospechoso).
      4. Filtro de health profile (alérgenos, dieta, gluten en celíaco, alcohol en embarazo).
      5. Orden: tier desc, precio asc.
    """
    ingredient_lower = ingredient.lower().strip()
    catalog = _ensure_chef_index(catalog)

    name_lower = catalog["_chef_name_lower"]
    cp_lower = catalog["_chef_cp_lower"]
    cat_lower = catalog["_chef_cat_lower"]

    # Pre-filtro: descartar blacklist y sospechosos
    mask = ~catalog["_chef_blacklisted"] & ~catalog["_chef_suspicious"]
    if not mask.any():
        return []

    # Whitelist por categoría
    kws = INGREDIENT_CATEGORY_KEYWORDS.get(ingredient_lower)
    if kws:
        kw_re = "|".join(re.escape(k) for k in kws)
        cat_match = cp_lower.str.contains(kw_re, regex=True, na=False) | \
                    cat_lower.str.contains(kw_re, regex=True, na=False)
    else:
        ing_re = re.escape(ingredient_lower)
        cat_match = cp_lower.str.contains(ing_re, regex=True, na=False) | \
                    cat_lower.str.contains(ing_re, regex=True, na=False)
    mask &= cat_match
    if not mask.any():
        return []

    # Score de match (vectorizado en tres tiers)
    primary = ingredient_lower.split()[-1]
    variants = _plural_singular_variants(primary)

    nm = name_lower.where(mask, "")  # solo evalua donde mask=True; el resto vacío
    tier3_re = rf"\b{re.escape(ingredient_lower)}\b"
    tier3 = nm.str.contains(tier3_re, regex=True, na=False)

    tier2_re = "|".join(rf"\b{re.escape(v)}\b" for v in variants)
    tier2 = nm.str.contains(tier2_re, regex=True, na=False) & ~tier3

    substr_re = "|".join(re.escape(v) for v in variants + [primary])
    tier1 = nm.str.contains(substr_re, regex=True, na=False) & ~tier3 & ~tier2

    score = pd.Series(0, index=catalog.index, dtype=int)
    score = score.where(~tier1, 1)
    score = score.where(~tier2, 2)
    score = score.where(~tier3, 3)
    mask &= score > 0
    if not mask.any():
        return []

    candidates = catalog.loc[mask].copy()
    candidates["__score"] = score.loc[mask]

    # Filtro health profile (vectorizado)
    if hp and hp.is_active():
        def _set_col(col: str) -> pd.Series:
            return candidates.get(col, pd.Series([[]] * len(candidates),
                                                 index=candidates.index)).apply(
                lambda v: set(v or [])
            )

        allergens_col = _set_col("allergens")
        excludes_col = _set_col("dietary_excludes")
        medical_col = _set_col("medical_tags")

        ok = pd.Series(True, index=candidates.index)
        if hp.allergens:
            hp_allergens = set(hp.allergens)
            ok &= allergens_col.apply(lambda s: not (s & hp_allergens))
        if "celiaquia" in hp.conditions:
            ok &= medical_col.apply(lambda s: "contiene_gluten" not in s)
        if "embarazo" in hp.conditions:
            ok &= medical_col.apply(lambda s: "alcohol" not in s)
        if hp.diet == "vegano":
            vegano_block = {"contiene_carne", "contiene_pescado", "contiene_lacteo",
                            "contiene_huevo", "contiene_miel"}
            ok &= excludes_col.apply(lambda s: not (s & vegano_block))
        elif hp.diet == "vegetariano":
            veg_block = {"contiene_carne", "contiene_pescado"}
            ok &= excludes_col.apply(lambda s: not (s & veg_block))

        candidates = candidates.loc[ok]

    if candidates.empty:
        return []

    candidates = candidates.sort_values(by=["__score", "price"], ascending=[False, True])
    return [int(pid) for pid in candidates.head(n)["product_id"].tolist()]


def suggest_weekly_menu(catalog: pd.DataFrame, hp: HealthProfile,
                        max_dinners: int = 7) -> list[DinnerSuggestion]:
    """Devuelve hasta `max_dinners` sugerencias compatibles con el perfil."""
    menus = load_chef_menus()
    suggestions: list[DinnerSuggestion] = []
    cat_idx = catalog.set_index("product_id") if "product_id" in catalog.columns else catalog
    for dinner in menus["weekly_dinners"][:max_dinners]:
        ok, reason = _is_dinner_compatible(dinner, hp)
        if not ok:
            suggestions.append(DinnerSuggestion(
                day=dinner["day"], name=dinner["name"], technique=dinner["technique"],
                kcal_aprox=dinner.get("kcal_aprox", 0), tiempo_min=dinner.get("tiempo_min", 0),
                products=[], total_price=0.0, skipped_reason=reason,
            ))
            continue
        products = []
        total_price = 0.0
        for ing in dinner["core_ingredients"]:
            pids = _match_ingredient_to_products(ing, catalog, n=1, hp=hp)
            if not pids:
                continue
            pid = pids[0]
            try:
                row = cat_idx.loc[pid]
            except KeyError:
                continue
            price = float(row.get("price", 0))
            total_price += price
            products.append({
                "ingredient": ing,
                "product_id": int(pid),
                "name": str(row.get("name", "")),
                "price": price,
            })
        notes = []
        for cond in hp.conditions:
            if cond in dinner.get("compatible_conditions", []):
                notes.append(f"apta para {cond}")
        suggestions.append(DinnerSuggestion(
            day=dinner["day"], name=dinner["name"], technique=dinner["technique"],
            kcal_aprox=dinner.get("kcal_aprox", 0), tiempo_min=dinner.get("tiempo_min", 0),
            products=products, total_price=round(total_price, 2),
            compatibility_notes=notes, skipped_reason=None,
        ))
    return suggestions


def render_menu_text(suggestions: list[DinnerSuggestion]) -> str:
    lines = ["# Tu semana sana — sugerencia del chef\n"]
    total = 0.0
    for s in suggestions:
        if s.skipped_reason:
            lines.append(f"\n## {s.day.title()} — {s.name}")
            lines.append(f"  _Saltada: {s.skipped_reason}_")
            continue
        notes = f"  ({'; '.join(s.compatibility_notes)})" if s.compatibility_notes else ""
        lines.append(f"\n## {s.day.title()} — {s.name}{notes}")
        lines.append(f"  técnica: {s.technique}  ·  ~{s.kcal_aprox} kcal  ·  {s.tiempo_min} min")
        lines.append(f"  productos:")
        for p in s.products:
            lines.append(f"    - {p['name']}  ({p['price']:.2f} EUR)")
        lines.append(f"  total cena: {s.total_price:.2f} EUR")
        total += s.total_price
    lines.append(f"\n---\nTotal semana (cenas, sin desayuno/almuerzo): {total:.2f} EUR")
    return "\n".join(lines)
