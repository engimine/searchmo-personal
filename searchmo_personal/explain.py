"""Módulo de explicabilidad — escudo ético del módulo A.

Devuelve, en lenguaje claro, lo que el sistema ha inferido del cliente para
que el cliente lo vea y pueda corregirlo. Esto convierte la personalización en
"transparente y útil" en lugar de "creepy estilo Target pregnancy".

En producción este módulo serviría JSON al frontend; aquí lo imprime.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .features import CustomerProfile
from .life_event import LifeEventDetection


@dataclass
class CustomerInsights:
    customer_id: int
    declared_segment: str
    inferred_segment: str | None
    ticket_avg: float
    brand_pref: str
    format_pref: str
    top_repeat_products: list[tuple[str, int]]
    life_event: LifeEventDetection | None
    overrides_available: list[str]


def build_insights(profile: CustomerProfile, catalog: pd.DataFrame,
                   life_event: LifeEventDetection | None = None,
                   declared_segment: str | None = None) -> CustomerInsights:
    name_by_pid = catalog.set_index("product_id")["name"].to_dict()
    top = sorted(profile.repeat_freq.items(), key=lambda kv: -kv[1])[:5]
    top_named = [(name_by_pid.get(int(pid), str(pid)), int(round(freq * 100)))
                 for pid, freq in top]
    inferred = life_event.suggested_new_segment if (life_event and life_event.detected) else None
    return CustomerInsights(
        customer_id=profile.customer_id,
        declared_segment=declared_segment or profile.segment,
        inferred_segment=inferred,
        ticket_avg=profile.ticket_avg,
        brand_pref=profile.brand_pref,
        format_pref=profile.format_pref,
        top_repeat_products=top_named,
        life_event=life_event,
        overrides_available=[
            "edit_segment", "edit_brand_pref", "edit_format_pref",
            "disable_personalization", "remove_product_from_repeat",
        ],
    )


def render_insights_text(ins: CustomerInsights) -> str:
    lines = []
    lines.append(f"# Lo que el sistema sabe de ti — cliente #{ins.customer_id}")
    lines.append("")
    lines.append(f"- **Tu hogar (declarado):** {ins.declared_segment}")
    if ins.inferred_segment and ins.inferred_segment != ins.declared_segment:
        lines.append(f"- **Hogar inferido por tus compras:** {ins.inferred_segment} (puedes corregirlo)")
    lines.append(f"- **Ticket medio:** {ins.ticket_avg:.2f} €")
    lines.append(f"- **Marca preferida:** {ins.brand_pref}")
    lines.append(f"- **Formato preferido:** {ins.format_pref}")
    lines.append("")
    lines.append("## Productos que repites")
    if ins.top_repeat_products:
        for name, pct in ins.top_repeat_products:
            lines.append(f"- {name}  ({pct}%)")
    else:
        lines.append("- _aún no hay suficiente histórico_")
    lines.append("")
    if ins.life_event and ins.life_event.detected:
        lines.append("## Cambio detectado en tus compras")
        lines.append(f"**{ins.life_event.event_type}** (confianza {ins.life_event.confidence:.0%})")
        lines.append("")
        lines.append(ins.life_event.explanation)
        lines.append("")
        lines.append("¿Es correcto? Puedes confirmarlo o ignorarlo.")
        lines.append("")
    lines.append("## Tus controles")
    for ov in ins.overrides_available:
        lines.append(f"- {ov}")
    return "\n".join(lines)
