from .synth import make_catalog, make_customers, make_tickets, make_queries
from .synth_real import make_customers as make_customers_real
from .synth_real import make_tickets_real, make_queries_real
from .catalog_loader import load_real_catalog
from .medical_tags import add_medical_tags, summarize_tags
from .baseline import BaselineSearch
from .features import compute_personal_features, build_customer_profiles, FEATURE_NAMES, CustomerProfile
from .reranker import PersonalReranker
from .metrics import mrr, ndcg_at_k
from .walk_forward import walk_forward_eval
from .life_event import detect_life_event, evaluate_detector, LifeEventDetection
from .intent import parse_intent, filter_candidates_by_intent, expand_query_for_baseline, Intent
from .explain import build_insights, render_insights_text, CustomerInsights
from .health import (
    HealthProfile, HealthAdjustment,
    apply_health_filter, load_nutritionist_rules, explain_adjustment,
)
from .chef import (
    DinnerSuggestion, load_chef_menus, suggest_weekly_menu, render_menu_text,
)

__all__ = [
    "make_catalog", "make_customers", "make_tickets", "make_queries",
    "make_customers_real", "make_tickets_real", "make_queries_real",
    "load_real_catalog",
    "add_medical_tags", "summarize_tags",
    "BaselineSearch",
    "compute_personal_features", "build_customer_profiles", "FEATURE_NAMES", "CustomerProfile",
    "PersonalReranker",
    "mrr", "ndcg_at_k",
    "walk_forward_eval",
    "detect_life_event", "evaluate_detector", "LifeEventDetection",
    "parse_intent", "filter_candidates_by_intent", "expand_query_for_baseline", "Intent",
    "build_insights", "render_insights_text", "CustomerInsights",
    "HealthProfile", "HealthAdjustment",
    "apply_health_filter", "load_nutritionist_rules", "explain_adjustment",
    "DinnerSuggestion", "load_chef_menus", "suggest_weekly_menu", "render_menu_text",
]
