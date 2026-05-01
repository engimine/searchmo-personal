import numpy as np
import pandas as pd

from searchmo_personal.features import build_customer_profiles
from searchmo_personal.reranker import PersonalReranker


def _toy():
    catalog = pd.DataFrame([
        {"product_id": 0, "name": "leche entera Hacendado mediano", "category": "leche",
         "variant": "entera", "brand": "Hacendado", "format": "mediano", "price": 1.0,
         "popularity_prior": 0.5},
        {"product_id": 1, "name": "leche entera MarcaA mediano", "category": "leche",
         "variant": "entera", "brand": "MarcaA", "format": "mediano", "price": 1.2,
         "popularity_prior": 0.7},
    ])
    customers = pd.DataFrame([{
        "customer_id": 0, "segment": "pareja", "ticket_avg": 70.0,
        "brand_pref": "Hacendado", "format_pref": "mediano",
    }])
    tickets = pd.DataFrame([
        {"customer_id": 0, "week": 1, "product_id": 0, "qty": 5},
        {"customer_id": 0, "week": 2, "product_id": 0, "qty": 3},
    ])
    return catalog, customers, tickets


def test_passthrough_when_profile_empty():
    catalog, customers, _ = _toy()
    profiles = build_customer_profiles(customers, pd.DataFrame(columns=["customer_id", "week",
                                       "product_id", "qty"]), catalog, until_week=10)
    rr = PersonalReranker()
    baseline = [(1, 0.9), (0, 0.5)]
    out = rr.rerank(baseline, profiles[0], catalog, current_week=10)
    assert out == baseline  # sin perfil → pass-through


def test_reranker_promotes_repeat_product():
    catalog, customers, tickets = _toy()
    profiles = build_customer_profiles(customers, tickets, catalog, until_week=3)
    rr = PersonalReranker(blend_alpha=0.7)
    # baseline coloca el "no comprado" (id=1) por delante del "comprado" (id=0)
    baseline = [(1, 0.9), (0, 0.5)]
    out = rr.rerank(baseline, profiles[0], catalog, current_week=3)
    # El re-ranker personal debería subir el producto 0 (lo compra repetidamente)
    assert out[0][0] == 0
