"""Mini app web Flask para probar SearchMO Personal en navegador.

Arrancar:
    pip install flask
    cd 05_prototipo
    python -m app.app

Abre http://127.0.0.1:5000 en navegador.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Forzar línea-buffer en stdout para que los [init] aparezcan en tiempo real
# en consola (sin esto, Python buffea y parece que no pasa nada).
try:
    sys.stdout.reconfigure(line_buffering=True)  # py>=3.7
except AttributeError:
    pass

from datetime import datetime

from flask import Flask, jsonify, render_template, request

from searchmo_personal import (
    BaselineSearch,
    HealthProfile,
    add_medical_tags,
    apply_health_filter,
    build_customer_profiles,
    expand_query_for_baseline,
    filter_candidates_by_intent,
    load_nutritionist_rules,
    load_real_catalog,
    make_customers_real,
    make_tickets_real,
    parse_intent,
    PersonalReranker,
    suggest_weekly_menu,
)


def _step(msg: str, t0: float | None = None) -> float:
    """Imprime un paso de inicialización con cronometro."""
    now = time.time()
    if t0 is None:
        print(f"[init] {msg}", flush=True)
    else:
        print(f"[init] {msg} ({now - t0:.1f}s)", flush=True)
    return now


# ============================================================================
# Pre-cálculo al arrancar el proceso (~5-7 segundos en CPU estandar)
# ============================================================================
_T_TOTAL = time.time()
_t = _step("cargando catalogo real Mercadona...")
CATALOG = add_medical_tags(load_real_catalog())
_t = _step(f"{len(CATALOG)} productos en catalogo", _t)

_t = _step("generando customers + tickets sinteticos...")
CUSTOMERS = make_customers_real(n=120, seed=43)
TICKETS, _ = make_tickets_real(CATALOG, CUSTOMERS, n_weeks=8,
                                items_per_ticket_mean=12, pct_life_event=0.0, seed=44)
_t = _step("tickets sinteticos listos", _t)

_t = _step("entrenando baseline (CatBoost YetiRank simulado)...")
BASELINE = BaselineSearch(top_final=20).fit(CATALOG, TICKETS)
_t = _step("baseline listo", _t)

_t = _step("construyendo perfiles personales...")
PROFILES = build_customer_profiles(CUSTOMERS, TICKETS, CATALOG, until_week=9)
RULES = load_nutritionist_rules()
_t = _step(f"perfiles + reglas ({len(PROFILES)} clientes)", _t)

# Re-ranker personal (sin entrenar; usa heurística pass-through cuando no hay fit)
RERANKER = PersonalReranker(blend_alpha=0.55)

# ============================================================================
# Tres clientes ejemplo
# ============================================================================
CID_FAMILIA = int(CUSTOMERS[CUSTOMERS["segment"] == "familia_menores"].iloc[0]["customer_id"])
CID_PAREJA = int(CUSTOMERS[CUSTOMERS["segment"] == "pareja"].iloc[0]["customer_id"])

PERSONAS = {
    "anonimo": {
        "label": "Visitante anónimo",
        "description": "Sin perfil. Comportamiento SearchMO actual.",
        "customer_id": None,
        "health_profile": None,
    },
    "familia": {
        "label": "Familia con menores",
        "description": "Tiene perfil personal. Sin opt-in de salud.",
        "customer_id": CID_FAMILIA,
        "health_profile": None,
    },
    "celiaca": {
        "label": "Celíaca + hipertensa + alergia frutos secos",
        "description": "Perfil personal + opt-in salud activo (HARD exclusión gluten/frutos secos, SOFT alto sodio).",
        "customer_id": CID_PAREJA,
        "health_profile": HealthProfile(
            customer_id=CID_PAREJA,
            opt_in=True,
            opt_in_at=datetime.now(),
            conditions=["hipertension", "celiaquia"],
            allergens=["frutos_secos"],
        ),
    },
}

_total = time.time() - _T_TOTAL
print(f"[init] LISTO en {_total:.1f}s -> abre http://127.0.0.1:5000", flush=True)

# ============================================================================
# Flask app
# ============================================================================
app = Flask(__name__, template_folder="templates", static_folder="static")


@app.before_request
def _log_request():
    from flask import request as _req
    print(f"[req] {_req.method} {_req.path}", flush=True)


@app.route("/")
def index():
    return render_template("index.html", personas=PERSONAS)


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "version": "v2-waitress"})


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    persona_key = request.args.get("persona", "anonimo")
    persona = PERSONAS.get(persona_key, PERSONAS["anonimo"])
    if not q:
        return jsonify({"error": "empty query"}), 400

    intent = parse_intent(q)
    q_eff = expand_query_for_baseline(intent)

    # 1. Baseline (lo que SearchMO actual devolvería)
    baseline_ranking = BASELINE.search(q_eff, k=30)
    if intent.is_natural_language:
        kept = filter_candidates_by_intent(
            CATALOG, [pid for pid, _ in baseline_ranking], intent
        )
        baseline_ranking = [(p, s) for p, s in baseline_ranking if p in kept]
    baseline_ranking = baseline_ranking[:10]

    # 2. Personalizado: depende de persona
    cid = persona["customer_id"]
    hp = persona["health_profile"]

    if cid is None:
        personalized_ranking = list(baseline_ranking)
        adjustment_summary = None
    else:
        # Si hay opt-in salud → aplicar HARD/SOFT/PROMOTE PRIMERO
        if hp is not None and hp.is_active():
            cand_ids = [pid for pid, _ in baseline_ranking]
            survivors, mults, adj = apply_health_filter(CATALOG, cand_ids, hp, RULES)
            ranking_health = [
                (pid, score * mults.get(pid, 1.0))
                for pid, score in baseline_ranking if pid in survivors
            ]
            ranking_health.sort(key=lambda kv: -kv[1])
            adjustment_summary = {
                "rules_applied": adj.rules_applied,
                "n_excluded": len(adj.excluded),
                "excluded_examples": [
                    {"pid": int(p), "reason": r,
                     "name": str(CATALOG[CATALOG["product_id"] == p].iloc[0]["name"])
                     if (CATALOG["product_id"] == p).any() else f"#{p}"}
                    for p, r in adj.excluded[:3]
                ],
                "n_penalized": len(adj.penalized),
                "n_promoted": len(adj.promoted),
            }
        else:
            ranking_health = list(baseline_ranking)
            adjustment_summary = None

        # Re-ranker personal (sobre el resultado anterior)
        profile = PROFILES.get(cid)
        if profile is None:
            personalized_ranking = ranking_health
        else:
            personalized_ranking = RERANKER.rerank(
                ranking_health[:20], profile, CATALOG, current_week=9
            )[:10]

    def serialize(ranking):
        out = []
        for i, (pid, score) in enumerate(ranking, start=1):
            row = CATALOG[CATALOG["product_id"] == pid].iloc[0]
            tags = list(row.get("medical_tags") or [])
            allergens = list(row.get("allergens") or [])
            out.append({
                "rank": i,
                "pid": int(pid),
                "name": str(row["name"]),
                "category": str(row.get("category_path") or row.get("category") or ""),
                "price": float(row["price"]),
                "score": float(score),
                "tags": tags[:4],
                "allergens": allergens[:3],
            })
        return out

    return jsonify({
        "query": q,
        "intent": {
            "is_natural_language": intent.is_natural_language,
            "diet": intent.diet,
            "meal": intent.meal,
            "time_pref": intent.time_pref,
            "price_pref": intent.price_pref,
            "target_categories": intent.target_categories[:6],
        },
        "persona": persona["label"],
        "baseline": serialize(baseline_ranking),
        "personalized": serialize(personalized_ranking),
        "health_adjustment": adjustment_summary,
    })


@app.route("/api/profile/<persona_key>")
def api_profile(persona_key: str):
    persona = PERSONAS.get(persona_key)
    if not persona:
        return jsonify({"error": "unknown persona"}), 404
    cid = persona["customer_id"]
    if cid is None:
        return jsonify({
            "persona": persona["label"],
            "has_profile": False,
        })
    profile = PROFILES.get(cid)
    if profile is None:
        return jsonify({"persona": persona["label"], "has_profile": False})

    name_by_pid = CATALOG.set_index("product_id")["name"].to_dict()
    top_repeat = sorted(profile.repeat_freq.items(), key=lambda kv: -kv[1])[:5]
    top_named = [
        {"name": name_by_pid.get(int(p), str(p)), "freq_pct": int(round(f * 100))}
        for p, f in top_repeat
    ]
    hp = persona["health_profile"]
    return jsonify({
        "persona": persona["label"],
        "description": persona["description"],
        "has_profile": True,
        "segment": profile.segment,
        "ticket_avg": round(profile.ticket_avg, 2),
        "brand_pref": profile.brand_pref,
        "format_pref": profile.format_pref,
        "top_repeat_products": top_named,
        "health_optin": hp.to_summary() if hp else None,
    })


@app.route("/api/menu/<persona_key>")
def api_menu(persona_key: str):
    persona = PERSONAS.get(persona_key)
    if not persona or not persona.get("health_profile"):
        return jsonify({"error": "menu solo disponible con opt-in salud"}), 400
    hp = persona["health_profile"]
    _t = time.time()
    menu = suggest_weekly_menu(CATALOG, hp, max_dinners=7)
    print(f"[api_menu] suggest_weekly_menu: {time.time()-_t:.2f}s", flush=True)
    out = []
    for s in menu:
        if s.skipped_reason:
            out.append({
                "day": s.day,
                "name": s.name,
                "skipped_reason": s.skipped_reason,
            })
            continue
        out.append({
            "day": s.day,
            "name": s.name,
            "technique": s.technique,
            "kcal": s.kcal_aprox,
            "tiempo_min": s.tiempo_min,
            "compatibility_notes": s.compatibility_notes,
            "products": [
                {"name": p["name"], "price": p["price"]}
                for p in s.products
            ],
            "total_price": s.total_price,
        })
    return jsonify({
        "persona": persona["label"],
        "menu": out,
        "total_week": round(sum(s.total_price for s in menu if not s.skipped_reason), 2),
    })


if __name__ == "__main__":
    # Servir con waitress (estable en Windows). El dev server de Flask/Werkzeug
    # tiene latencias extrañas en Windows con localhost.
    try:
        from waitress import serve
        print("[init] sirviendo con waitress en http://127.0.0.1:5000", flush=True)
        serve(app, host="127.0.0.1", port=5000, threads=4)
    except ImportError:
        print("[init] waitress no instalado, usando Werkzeug dev server", flush=True)
        app.run(host="127.0.0.1", port=5000, debug=False)
