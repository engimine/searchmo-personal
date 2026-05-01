"""Capa de salud — opt-in, RGPD-compliant.

Principio: condiciones médicas y alergias son DATO SENSIBLE (RGPD art. 9).
Se exige opt-in EXPLÍCITO. Sin opt-in, este módulo no actúa.

Comportamiento:
  HARD exclusions: producto se elimina del ranking (alérgenos, alcohol en embarazo, gluten en celíaco).
  SOFT penalties:  score del producto baja (alto sodio en hipertenso, alto azúcar en diabético).
  PROMOTE:         score del producto sube (pescado azul para colesterol, fibra para diabetes).

Auditable: cada modificación se devuelve con su razón en `HealthAdjustment`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RULES_PATH = DATA_DIR / "nutritionist_rules.json"


def load_nutritionist_rules() -> dict:
    with RULES_PATH.open(encoding="utf-8") as f:
        return json.load(f)


@dataclass
class HealthProfile:
    """Perfil de salud del cliente. SOLO se usa si opt_in=True."""
    customer_id: int
    opt_in: bool = False
    opt_in_at: datetime | None = None
    conditions: list[str] = field(default_factory=list)   # hipertension, diabetes, ...
    allergens: list[str] = field(default_factory=list)    # frutos_secos, marisco, ...
    diet: str | None = None                                # vegano, vegetariano
    explicit_overrides: dict[int, str] = field(default_factory=dict)  # pid -> "always_show" | "always_hide"

    def is_active(self) -> bool:
        return self.opt_in and (bool(self.conditions) or bool(self.allergens) or bool(self.diet))

    def to_summary(self) -> dict:
        return {
            "opt_in": self.opt_in,
            "opt_in_at": self.opt_in_at.isoformat() if self.opt_in_at else None,
            "conditions": list(self.conditions),
            "allergens": list(self.allergens),
            "diet": self.diet,
            "n_overrides": len(self.explicit_overrides),
        }


@dataclass
class HealthAdjustment:
    """Resultado de aplicar la capa de salud — auditable, mostrable al cliente."""
    excluded: list[tuple[int, str]] = field(default_factory=list)        # (pid, motivo)
    penalized: list[tuple[int, float, list[str]]] = field(default_factory=list)
    promoted: list[tuple[int, float, list[str]]] = field(default_factory=list)
    base_candidates: int = 0
    final_candidates: int = 0
    rules_applied: list[str] = field(default_factory=list)


def _tags_of(catalog: pd.DataFrame, pid: int) -> set[str]:
    try:
        row = catalog.loc[pid]
    except KeyError:
        return set()
    out: set[str] = set()
    out.update(row.get("medical_tags", []) or [])
    out.update(row.get("allergens", []) or [])
    out.update(row.get("dietary_excludes", []) or [])
    return out


def apply_health_filter(
    catalog: pd.DataFrame,
    candidate_ids: list[int],
    health_profile: HealthProfile,
    rules: dict | None = None,
) -> tuple[list[int], dict[int, float], HealthAdjustment]:
    """Aplica HARD/SOFT/PROMOTE.

    Devuelve:
      - lista de candidate_ids tras HARD exclusions
      - dict pid -> multiplicador de score (1.0 = sin cambio, <1 penalizado, >1 promovido)
      - HealthAdjustment con metadatos auditables
    """
    adj = HealthAdjustment(base_candidates=len(candidate_ids))
    multipliers: dict[int, float] = {pid: 1.0 for pid in candidate_ids}

    if not health_profile.is_active():
        adj.final_candidates = len(candidate_ids)
        return candidate_ids, multipliers, adj

    rules = rules or load_nutritionist_rules()
    cat_idx = catalog.set_index("product_id") if "product_id" in catalog.columns else catalog

    hard_exclude_set: set[str] = set()
    soft_penalize: list[tuple[set[str], float, str]] = []   # (tags, penalty, source)
    promote: list[tuple[set[str], float, str]] = []

    # Acumula reglas activas según perfil del cliente
    for cond in health_profile.conditions:
        cond_rule = rules["conditions"].get(cond)
        if not cond_rule:
            continue
        adj.rules_applied.append(f"condition:{cond}")
        hard_exclude_set.update(cond_rule.get("hard_exclude_tags", []))
        if cond_rule.get("soft_penalize_tags"):
            soft_penalize.append((set(cond_rule["soft_penalize_tags"]),
                                  float(cond_rule.get("soft_penalty", 0.4)),
                                  cond))
        if cond_rule.get("promote_tags"):
            promote.append((set(cond_rule["promote_tags"]),
                            float(cond_rule.get("promote_boost", 0.25)),
                            cond))

    for allergen in health_profile.allergens:
        allergen_rule = rules["allergens"].get(allergen)
        if not allergen_rule:
            continue
        adj.rules_applied.append(f"allergen:{allergen}")
        hard_exclude_set.update(allergen_rule.get("hard_exclude_tags", []))

    if health_profile.diet:
        diet_rule = rules["diets"].get(health_profile.diet)
        if diet_rule:
            adj.rules_applied.append(f"diet:{health_profile.diet}")
            hard_exclude_set.update(diet_rule.get("hard_exclude_tags", []))
            if diet_rule.get("promote_tags"):
                promote.append((set(diet_rule["promote_tags"]),
                                float(diet_rule.get("promote_boost", 0.25)),
                                health_profile.diet))

    # Aplica HARD primero
    survivors: list[int] = []
    for pid in candidate_ids:
        # explicit override
        if health_profile.explicit_overrides.get(pid) == "always_hide":
            adj.excluded.append((pid, "override_cliente"))
            continue
        if health_profile.explicit_overrides.get(pid) == "always_show":
            survivors.append(pid)
            continue
        tags = _tags_of(cat_idx, pid)
        intersect = tags & hard_exclude_set
        if intersect:
            adj.excluded.append((pid, ", ".join(sorted(intersect))))
            continue
        survivors.append(pid)

    # Aplica SOFT y PROMOTE sobre supervivientes
    new_multipliers: dict[int, float] = {}
    for pid in survivors:
        mult = 1.0
        tags = _tags_of(cat_idx, pid)
        applied_penalties = []
        applied_promotes = []
        for tagset, penalty, source in soft_penalize:
            if tags & tagset:
                mult *= (1.0 - penalty)
                applied_penalties.append(source)
        for tagset, boost, source in promote:
            if tags & tagset:
                mult *= (1.0 + boost)
                applied_promotes.append(source)
        if applied_penalties:
            adj.penalized.append((pid, mult, applied_penalties))
        if applied_promotes:
            adj.promoted.append((pid, mult, applied_promotes))
        new_multipliers[pid] = mult

    adj.final_candidates = len(survivors)
    return survivors, new_multipliers, adj


def explain_adjustment(catalog: pd.DataFrame, adj: HealthAdjustment, n_examples: int = 3) -> str:
    """Devuelve texto humano sobre qué hizo la capa salud — para la UI de explicabilidad."""
    cat_idx = catalog.set_index("product_id") if "product_id" in catalog.columns else catalog
    lines = []
    lines.append(
        f"Reglas aplicadas: {', '.join(adj.rules_applied) or 'ninguna'}. "
        f"Candidatos antes: {adj.base_candidates}, después: {adj.final_candidates}."
    )
    if adj.excluded:
        lines.append(f"\nProductos excluidos ({len(adj.excluded)}):")
        for pid, reason in adj.excluded[:n_examples]:
            try:
                name = cat_idx.loc[pid]["name"]
            except KeyError:
                name = f"#{pid}"
            lines.append(f"  - {name} (motivo: {reason})")
        if len(adj.excluded) > n_examples:
            lines.append(f"  ... y {len(adj.excluded)-n_examples} más")
    if adj.penalized:
        lines.append(f"\nProductos con score reducido ({len(adj.penalized)}):")
        for pid, mult, sources in adj.penalized[:n_examples]:
            try:
                name = cat_idx.loc[pid]["name"]
            except KeyError:
                name = f"#{pid}"
            lines.append(f"  - {name}  ({mult:.2f}x · por: {', '.join(sources)})")
    if adj.promoted:
        lines.append(f"\nProductos promovidos ({len(adj.promoted)}):")
        for pid, mult, sources in adj.promoted[:n_examples]:
            try:
                name = cat_idx.loc[pid]["name"]
            except KeyError:
                name = f"#{pid}"
            lines.append(f"  - {name}  ({mult:.2f}x · por: {', '.join(sources)})")
    return "\n".join(lines)
