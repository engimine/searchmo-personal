"""Detector de tags médicos sobre el catálogo real.

Principio rector: **mejor missing que falso positivo**. Si no detectamos un tag
con seguridad razonable, no lo aplicamos. Esto es crítico cuando el tag
desencadena una EXCLUSIÓN dura (alergeno → no se muestra el producto).

Operación: enriquece el DataFrame del catálogo con dos columnas:
  - `medical_tags`: list[str] — propiedades nutricionales positivas y negativas
  - `allergens`: list[str] — alergenos detectados (frutos_secos, marisco, etc.)
  - `dietary_excludes`: list[str] — qué dietas excluyen este producto (carne, pescado, lacteo...)
"""
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

# --- Reglas de detección ------------------------------------------------------

# Listas de keywords mantenidas conservadoras. Si dudas, NO marcar.
RX = lambda pat: re.compile(pat, re.IGNORECASE)

POSITIVE_RULES = {
    "bajo_sodio": [RX(r"\bsin sal\b|\bsin sodio\b|\b0%\s*sal\b|\bbajo en sal\b|\breducido en sal\b")],
    "bajo_azucar": [RX(r"\bsin az[uú]car\b|\b0%\s*az[uú]car\b|\bsin az[uú]cares?\s+a[ñn]adidos?\b|\b0\s*g\s*az[uú]car\b")],
    "bajo_grasa_saturada": [RX(r"\b0%\s*mat[. ]?grasa\b|\b0%\s*grasa\b|\bdesnatad[oa]\b|\blight\b|\bsemi[- ]?desnatad[oa]\b")],
    "sin_gluten": [RX(r"\bsin gluten\b|\bgluten[- ]?free\b")],
    "fibra": [RX(r"\b(rico|fuente|alto)\s+en\s+fibra\b|\bcon\s+fibra\b")],
    "integral": [RX(r"\bintegral(es)?\b")],
    "fruta_fresca": [RX(r"")],   # se asigna por categoría, no por nombre (más fiable)
    "verdura_fresca": [RX(r"")],
    "legumbre": [RX(r"")],
    "pescado_azul": [RX(r"\b(salm[oó]n|sardin|caball|at[uú]n|arenque|boquer[oó]n|jurel|trucha)")],
    "fruto_seco_natural": [RX(r"\b(almendra|nuez|avellana|pistacho)s?\b.*natural|\bnatural\b.*\b(almendra|nuez|avellana|pistacho)s?\b")],
    "aceite_oliva": [RX(r"\baceite\s+(de\s+)?oliva\b")],
    "vegano": [RX(r"\bvegano|veganos?\b|\bplant[- ]?based\b")],
    "vegetariano": [RX(r"\bvegetariano|vegetarianos?\b")],
}

NEGATIVE_RULES = {
    "alto_sodio": [
        RX(r"\b(jam[oó]n serrano|jam[oó]n curado|chorizo|salchich[oó]n|cecina|panceta|bacon|tocino)\b"),
        RX(r"\b(snack|aperitivo|patatas?|fritos?|chips?)\s.*(sal|salad)"),
        RX(r"\bcaldo\s+concentrado\b|\bcubitos?\b"),
    ],
    "alto_azucar": [
        RX(r"\b(bolleria|magdalena|donut|cruasán|croissant|napolitana|sobao|bizcocho|galleta\b.*chocolate|chocolate\s+(con\s+)?leche)\b"),
        RX(r"\b(refresco\s+(de\s+)?(cola|naranja|lim[oó]n)|n[eé]ctar|zumo\s+azucarado)\b"),
        RX(r"\bcaramel|gomin|chuche|nube\b"),
    ],
    "alto_grasa_saturada": [
        RX(r"\b(mantequilla|manteca|nata\b|crema\s+de\s+leche|tocino|panceta|bacon)\b"),
        RX(r"\bqueso\s+(curado|añejo|manchego curado)\b"),
        RX(r"\b(jam[oó]n\s+curado|chorizo|salchich[oó]n|cecina|sobrasada)\b"),
    ],
    "embutido_curado": [RX(r"\b(jam[oó]n serrano|jam[oó]n curado|chorizo|salchich[oó]n|cecina|sobrasada|fuet|lomo embuchado)\b")],
    "snack_salado": [RX(r"\b(patatas? fritas?|chips|nachos|cortezas|gusanitos|kikos)\b")],
    "conserva_salada": [RX(r"\b(en\s+aceite|en\s+escabeche|en\s+salm[ue]ra)\b")],
    "azucarado": [RX(r"\b(azucarad[oa]|con\s+az[uú]car|miel\s+a[ñn]adid)")],
    "bolleria": [RX(r"\b(bolleria|magdalena|donut|cruasán|croissant|napolitana|sobao|bizcocho)\b")],
    "refresco_azucarado": [RX(r"\b(refresco|cola)\b(?!.*\b(0%|zero|sin az[uú]car))")],
    "queso_curado": [RX(r"\bqueso\s+(curado|añejo|viejo|manchego curado)\b")],
    "alcohol": [RX(r"\b(vino|cerveza|whisky|whiskey|ron\b|ginebra|vermut|cava|champ[aá]n|champagne|brandy|tequila|vodka|licor|sidra)\b")],
    "atun_rojo": [RX(r"\bat[uú]n\s+rojo\b")],
    "lacteo_no_pasteurizado": [RX(r"\b(leche\s+cruda|queso\s+(crudo|sin\s+pasteur))\b")],
    "embutido_curado_crudo": [RX(r"\b(jam[oó]n serrano|jam[oó]n curado|chorizo|salchich[oó]n|cecina|sobrasada)\b")],
    "pescado_crudo": [RX(r"\b(sushi|sashimi|carpaccio|tartar)\b")],
    "cafeina_alta": [RX(r"\bcaf[eé]\s+(natural|torrefacto|expreso|espresso)\b|\benerg[eé]tic")],
}

ALLERGEN_RULES = {
    "frutos_secos": [
        RX(r"\b(almendra|nuez|avellana|cacahuete|pistacho|anacardo|pi[ñn]ones?|man[ií]|nueces)s?\b"),
        # Semillas que con frecuencia comparten línea de producción con frutos secos
        # → para alergia grave preferimos falsos positivos a falsos negativos.
        RX(r"\bpipas?\b"),
        RX(r"\bsemillas?\s+de\s+(calabaza|girasol|s[eé]samo|sésamo|chía|chia|lino)\b"),
    ],
    "marisco": [RX(r"\b(gamba|langostino|cigala|marisco|mejill[oó]n|almeja|navaja|berberecho|pulpo|calamar|sepia|chipir[oó]n|cangrejo|n[eé]cora|centollo|buey de mar|percebe|vieira)s?\b")],
    "soja": [RX(r"\bsoja\b|\bsoybean\b|\btofu\b|\btempeh\b|\bedamame\b|\blecitina de soja\b|\bsalsa de soja\b")],
    "huevo": [RX(r"\bhuevo|\btortilla\b|\bmayonesa\b")],
    "lacteo": [RX(r"\b(leche|yogur|queso|nata|mantequilla|kefir|cuajada|requesón|mascarpone|mozzarella|gorgonzola|cheddar|gouda|parmesano|feta|ricotta|burrata|brie|camembert|roquefort|crema\s+de\s+leche)\b")],
    # Gluten: detección agresiva. Para alergia grave (celíaco), preferimos
    # falsos positivos a falsos negativos. Solo se descarta si "sin gluten" está explícito.
    "gluten": [
        # Cereales con gluten declarados
        RX(r"\b(harina\s+de\s+trigo|trigo|cebada|centeno|espelta|s[eé]mola|cuscús|cous-cous|kamut|panko|bulgur|seitan|seitán)\b"),
        # Productos de panificación / bollería
        RX(r"\b(galleta|bizcocho|magdalena|donut|cruas[aá]n|croissant|sobao|brioche|panecillo|tarta|brownie|muffin|barquillo|oblea|tortita)s?\b"),
        # Pasta y derivados
        RX(r"\b(macarron|espagueti|fideo|tallarin|tagliatelle|raviol|tortellini|lasaña|ñoqui|nyoqui|cannelon|spaguetti)s?\b"),
        # Rebozados y empanados — usamos prefijo + sufijo libre para matchear todas las flexiones.
        RX(r"\b(croquet|empanad|empanadill|rebozad|fritter|crujient|crispy|precocinad|pre-cocinad)\w*"),
        RX(r"\b(varita|nugget|san\s?jacob|flaut|finger|figurit)\w*"),
        # Estilos de cocinado que casi siempre llevan rebozado de harina de trigo
        RX(r"\b(a\s+la\s+romana|tempura|milanesa|gabardina|orly|villaroy)\b"),
        # Palitos de pescado / carne (procesado con harina)
        RX(r"\bpalitos?\s+de\s+(merluza|pescado|cangrejo|pollo|jam[oó]n|queso)\b"),
        # Productos "elaborados" de pescado/carne suelen llevar harina (almojábanas, surimi, salchichas elaboradas, etc.)
        RX(r"\belaborad\w*\s+(de|con)\s+\w+"),
        RX(r"\b(surimi|salchich)\w*"),
        # Pan y pasta sin sufijo "sin gluten"
        RX(r"\bpan\b(?!.*\bsin\s+gluten\b)"),
        RX(r"\bpasta\b(?!.*\bsin\s+gluten\b)"),
        RX(r"\bpizza\b(?!.*\bsin\s+gluten\b)"),
        # Harinas excepto las explícitamente sin gluten
        RX(r"\bharina\b(?!.*\b(arroz|garbanzo|maíz|coco|almendra|trigo\s+sarraceno|avena\s+sin\s+gluten|sin\s+gluten))"),
    ],
}

# Tags por categoría (más fiable que por nombre cuando hay subcategoría limpia)
CATEGORY_TAG_RULES = {
    "fruta_fresca": ["fruta", "manzana", "naranja", "platano", "pera", "uva", "fresa", "kiwi", "melon"],
    "verdura_fresca": ["verdura", "tomate", "lechuga", "pepino", "pimiento", "calabacín", "berenjena", "espinaca"],
    "legumbre": ["legumbre", "lenteja", "garbanzo", "alubia", "judia"],
    "bajo_sodio": ["agua", "fruta", "verdura"],   # baselines naturales
    "fruto_seco_natural": ["frutos secos"],
    "contiene_carne": ["carne", "pollo", "ternera", "cerdo", "cordero", "embutido", "salchicha", "hamburguesa"],
    "contiene_pescado": ["pescado", "atun", "salmon", "merluza", "bacalao", "sardina", "boqueron", "marisco"],
    "contiene_lacteo": ["leche", "yogur", "queso", "nata", "mantequilla", "lácteo", "lacteo"],
    "contiene_huevo": ["huevo"],
    "contiene_miel": ["miel"],
}

DIET_EXCLUDE_RULES_BY_CATEGORY_OR_NAME = {
    "contiene_carne": [
        RX(r"\b(pollo|ternera|cerdo|cordero|cabra|conejo|pavo|pato|jam[oó]n|chorizo|salchich[oó]n|salchicha|hamburguesa|carne|embutido|magro|solomillo|filete|pechuga|alit|costill)")
    ],
    "contiene_pescado": [RX(r"\b(at[uú]n|salm[oó]n|merluza|bacalao|sardina|boquer[oó]n|trucha|lubina|dorada|pez|pescado|gamba|langostino|marisco|mejill[oó]n|almeja|pulpo|calamar)\b")],
    "contiene_miel": [RX(r"\bmiel\b")],
}


def _detect_tags(text: str) -> list[str]:
    """Devuelve tags positivos detectados sobre el texto."""
    found = []
    for tag, patterns in POSITIVE_RULES.items():
        for rx in patterns:
            if rx.pattern and rx.search(text):
                found.append(tag)
                break
    for tag, patterns in NEGATIVE_RULES.items():
        for rx in patterns:
            if rx.search(text):
                found.append(tag)
                break
    return list(dict.fromkeys(found))   # unique-stable


def _detect_allergens(text: str) -> list[str]:
    found = []
    for allergen, patterns in ALLERGEN_RULES.items():
        for rx in patterns:
            if rx.search(text):
                found.append(allergen)
                break
    return list(dict.fromkeys(found))


def _detect_dietary_excludes(text: str) -> list[str]:
    found = []
    for tag, patterns in DIET_EXCLUDE_RULES_BY_CATEGORY_OR_NAME.items():
        for rx in patterns:
            if rx.search(text):
                found.append(tag)
                break
    return list(dict.fromkeys(found))


def _category_tags(category_path: str) -> list[str]:
    cat = (category_path or "").lower()
    tags = []
    for tag, kws in CATEGORY_TAG_RULES.items():
        if any(kw in cat for kw in kws):
            tags.append(tag)
    return tags


def add_medical_tags(catalog: pd.DataFrame) -> pd.DataFrame:
    """Enriquece DataFrame del catálogo con columnas medical_tags, allergens, dietary_excludes."""
    df = catalog.copy()
    medical_tags: list[list[str]] = []
    allergens: list[list[str]] = []
    dietary_excludes: list[list[str]] = []
    for _, row in df.iterrows():
        text = f"{row.get('name','')} {row.get('category_path','')} {row.get('category','')}"
        m = _detect_tags(text)
        m = list(dict.fromkeys(m + _category_tags(row.get('category_path', ''))))
        a = _detect_allergens(text)
        d = _detect_dietary_excludes(text)
        # Si se detecta carne / pescado / huevo / miel / lacteo en categoría, también es exclusión dieta
        for cat_tag in _category_tags(row.get('category_path', '')):
            if cat_tag.startswith("contiene_") and cat_tag not in d:
                d.append(cat_tag)
        # Mapeo allergen → exclusion (para uso unificado)
        if "lacteo" in a and "contiene_lacteo" not in d:
            d.append("contiene_lacteo")
        if "huevo" in a and "contiene_huevo" not in d:
            d.append("contiene_huevo")
        if "gluten" in a and "contiene_gluten" not in m:
            m.append("contiene_gluten")
        medical_tags.append(m)
        allergens.append(a)
        dietary_excludes.append(d)
    df["medical_tags"] = medical_tags
    df["allergens"] = allergens
    df["dietary_excludes"] = dietary_excludes
    return df


def summarize_tags(catalog: pd.DataFrame) -> dict:
    """Para mostrar en el demo: cuántos productos llevan cada tag."""
    summary: dict[str, int] = {}
    for col in ("medical_tags", "allergens", "dietary_excludes"):
        for tags in catalog[col]:
            for t in tags:
                summary[t] = summary.get(t, 0) + 1
    return dict(sorted(summary.items(), key=lambda kv: -kv[1]))
