import numpy as np
import pandas as pd

from searchmo_personal.features import (
    build_customer_profiles,
    compute_personal_features,
    FEATURE_NAMES,
)


def _toy():
    catalog = pd.DataFrame([
        {"product_id": 0, "name": "leche entera Hacendado mediano", "category": "leche",
         "variant": "entera", "brand": "Hacendado", "format": "mediano", "price": 1.0,
         "popularity_prior": 0.5},
        {"product_id": 1, "name": "leche entera MarcaA mediano", "category": "leche",
         "variant": "entera", "brand": "MarcaA", "format": "mediano", "price": 1.2,
         "popularity_prior": 0.4},
    ])
    customers = pd.DataFrame([{
        "customer_id": 0, "segment": "pareja", "ticket_avg": 70.0,
        "brand_pref": "Hacendado", "format_pref": "mediano",
    }])
    tickets = pd.DataFrame([
        {"customer_id": 0, "week": 1, "product_id": 0, "qty": 3},
        {"customer_id": 0, "week": 2, "product_id": 0, "qty": 2},
    ])
    return catalog, customers, tickets


def test_feature_names_count():
    assert len(FEATURE_NAMES) == 7


def test_pass_through_when_no_history():
    catalog, customers, _ = _toy()
    profiles = build_customer_profiles(customers, pd.DataFrame(columns=["customer_id", "week",
                                       "product_id", "qty"]), catalog, until_week=10)
    feats = compute_personal_features(profiles[0], catalog, [0, 1], current_week=10)
    assert np.allclose(feats, 0.0)


def test_repeat_purchase_higher_for_loyal_product():
    catalog, customers, tickets = _toy()
    profiles = build_customer_profiles(customers, tickets, catalog, until_week=3)
    feats = compute_personal_features(profiles[0], catalog, [0, 1], current_week=3)
    # producto 0 comprado, producto 1 no → repeat_freq mayor en 0
    assert feats[0, 0] > feats[1, 0]


def test_brand_match_distinguishes():
    catalog, customers, tickets = _toy()
    profiles = build_customer_profiles(customers, tickets, catalog, until_week=3)
    feats = compute_personal_features(profiles[0], catalog, [0, 1], current_week=3)
    # producto 0 = Hacendado (preferida), producto 1 = MarcaA
    assert feats[0, 3] == 1.0
    assert feats[1, 3] == 0.0
