"""Demo v2: catalogo real + Tier 1 (personal+intent) + Tier 3 (salud opt-in + chef).

NO ejecuta el modulo A (life event) en el flujo principal: necesita refactor para
ser presentable. Si lo quieres ver, ejecuta scripts/run_demo_real.py.

Tres clientes ejemplo:
  1. Sin perfil: comportamiento = SearchMO actual.
  2. Con perfil personal (sin opt-in salud): re-rank por preferencias.
  3. Con perfil personal + opt-in salud (hipertension + dieta sin gluten):
     - HARD exclude productos con gluten
     - SOFT penalize alto sodio
     - PROMOTE bajo sodio
     - Sugerencia de menu semanal compatible

Datos: catalogo Mercadona REAL (datania/mercadona-catalog, MIT) + tickets sinteticos.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from searchmo_personal import (  # noqa: E402
    load_real_catalog, add_medical_tags, summarize_tags,
    make_customers_real, make_tickets_real,
    BaselineSearch,
    build_customer_profiles,
    PersonalReranker,
    parse_intent, filter_candidates_by_intent, expand_query_for_baseline,
    HealthProfile, apply_health_filter, explain_adjustment, load_nutritionist_rules,
    suggest_weekly_menu, render_menu_text,
    build_insights, render_insights_text,
)


def section(title: str):
    print(f"\n{'=' * 76}\n  {title}\n{'=' * 76}")


def main() -> int:
    t0 = time.time()
    section("0) Catalogo real + tags medicos")
    catalog = load_real_catalog()
    catalog = add_medical_tags(catalog)
    print(f"   productos:        {len(catalog):,}")
    summary = summarize_tags(catalog)
    print("   tags top-15:")
    for k, v in list(summary.items())[:15]:
        print(f"     {k:<28}{v:>5}")

    section("1) Tickets sinteticos coherentes (8 semanas)")
    customers = make_customers_real(n=200, seed=43)
    tickets, _ = make_tickets_real(catalog, customers, n_weeks=8,
                                    items_per_ticket_mean=12,
                                    pct_life_event=0.0, seed=44)
    print(f"   hogares:          {len(customers)}")
    print(f"   tickets (lineas): {len(tickets):,}")

    section("2) Baseline pipeline (sin personalizacion)")
    baseline = BaselineSearch(top_final=20).fit(catalog, tickets)
    profiles = build_customer_profiles(customers, tickets, catalog, until_week=9)
    rules = load_nutritionist_rules()

    # ===========================================================================
    # CLIENTE A: sin perfil (visitante anonimo) -> SearchMO actual
    # ===========================================================================
    section("CLIENTE A - sin perfil (comportamiento SearchMO actual)")
    queries_a = ["leche", "pan", "cena rapida vegana barata"]
    for q in queries_a:
        intent = parse_intent(q)
        q_eff = expand_query_for_baseline(intent)
        ranking = baseline.search(q_eff, k=10)
        print(f"\n  > query: '{q}'  (intent: {'natural' if intent.is_natural_language else 'simple'})")
        for i, (pid, score) in enumerate(ranking[:5], 1):
            name = catalog[catalog['product_id'] == pid].iloc[0]['name']
            print(f"     {i}. {name[:70]}  ({score:.3f})")

    # ===========================================================================
    # CLIENTE B: con perfil personal pero SIN opt-in salud
    # ===========================================================================
    cid_b = int(customers.iloc[10]['customer_id'])
    profile_b = profiles[cid_b]
    section(f"CLIENTE B - cliente #{cid_b} con perfil personal (sin opt-in salud)")
    print(f"  segmento declarado: {profile_b.segment}")
    print(f"  ticket medio:       {profile_b.ticket_avg:.2f} EUR")
    print(f"  marca pref:         {profile_b.brand_pref}")

    reranker = PersonalReranker(blend_alpha=0.55)
    for q in queries_a:
        intent = parse_intent(q)
        q_eff = expand_query_for_baseline(intent)
        ranking_base = baseline.search(q_eff, k=20)
        if intent.is_natural_language:
            kept = filter_candidates_by_intent(catalog, [pid for pid, _ in ranking_base], intent)
            ranking_base = [(pid, sc) for pid, sc in ranking_base if pid in kept]
        ranking_pers = reranker.rerank(ranking_base, profile_b, catalog, current_week=9)
        print(f"\n  > query: '{q}'")
        print("     Personalizado:")
        for i, (pid, score) in enumerate(ranking_pers[:5], 1):
            name = catalog[catalog['product_id'] == pid].iloc[0]['name']
            print(f"       {i}. {name[:70]}  ({score:.3f})")

    # ===========================================================================
    # CLIENTE C: perfil personal + opt-in salud + sugerencia de menu
    # ===========================================================================
    cid_c = int(customers.iloc[11]['customer_id'])
    profile_c = profiles[cid_c]
    health_c = HealthProfile(
        customer_id=cid_c,
        opt_in=True,
        opt_in_at=datetime.now(),
        conditions=["hipertension", "celiaquia"],
        allergens=["frutos_secos"],
        diet=None,
    )
    section(f"CLIENTE C - cliente #{cid_c} con opt-in salud (hipertension + celiaquia + alergia frutos secos)")
    print(f"  perfil salud: {health_c.to_summary()}")

    queries_c = ["pan", "yogur", "cena rapida saludable"]
    for q in queries_c:
        intent = parse_intent(q)
        q_eff = expand_query_for_baseline(intent)
        ranking_base = baseline.search(q_eff, k=30)
        if intent.is_natural_language:
            kept = filter_candidates_by_intent(catalog, [pid for pid, _ in ranking_base], intent)
            ranking_base = [(pid, sc) for pid, sc in ranking_base if pid in kept]
        # Aplica capa salud (HARD + SOFT + PROMOTE)
        cand_ids = [pid for pid, _ in ranking_base]
        survivors, multipliers, adj = apply_health_filter(catalog, cand_ids, health_c, rules)
        ranking_health = [
            (pid, score * multipliers.get(pid, 1.0))
            for pid, score in ranking_base if pid in survivors
        ]
        ranking_health.sort(key=lambda kv: -kv[1])
        # Re-rank personal sobre el resultado de la capa salud
        ranking_final = reranker.rerank(ranking_health[:20], profile_c, catalog, current_week=9)
        print(f"\n  > query: '{q}'")
        print(f"     {explain_adjustment(catalog, adj, n_examples=2).splitlines()[0]}")
        print("     Top-5 con capa salud + personal:")
        for i, (pid, score) in enumerate(ranking_final[:5], 1):
            name = catalog[catalog['product_id'] == pid].iloc[0]['name']
            tags = catalog[catalog['product_id'] == pid].iloc[0]['medical_tags']
            tag_str = f"  [{', '.join(tags[:3])}]" if tags else ""
            print(f"       {i}. {name[:60]}{tag_str}  ({score:.3f})")

    # =====================================
    # Sugerencia de menu semanal (chef)
    # =====================================
    section(f"CLIENTE C - menu semanal sugerido por el chef (3-estrellas inspirado)")
    menu = suggest_weekly_menu(catalog, health_c, max_dinners=7)
    print(render_menu_text(menu))

    # ===========================================================================
    # Cierre
    # ===========================================================================
    section("Resumen demo v2")
    print("  Demostrado en este demo:")
    print("  - SearchMO comportamiento actual sin perfil (Cliente A).")
    print("  - Re-ranker personal (Tier 1) con preferencias personales (Cliente B).")
    print("  - Capa salud opt-in con HARD/SOFT/PROMOTE auditable (Cliente C).")
    print("  - Sugerencia de menu semanal con productos del catalogo real (Cliente C).")
    print(f"  Tiempo total: {time.time()-t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
