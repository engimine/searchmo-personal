"""Demo end-to-end del prototipo. Genera datos sintéticos, entrena baseline + reranker
personal, ejecuta walk-forward y muestra el uplift."""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Permite ejecutar como `python scripts/run_demo.py` sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from searchmo_personal import (  # noqa: E402
    make_catalog, make_customers, make_tickets, make_queries,
    walk_forward_eval,
)


def main() -> int:
    t0 = time.time()
    print("== searchmo_personal :: prototipo Mari para Mercadona Tech ==\n")

    print("1) Generando datos sinteticos...")
    catalog = make_catalog(n_products=200, seed=42)
    customers = make_customers(n=500, seed=43)
    tickets = make_tickets(catalog, customers, n_weeks=8, items_per_ticket_mean=12, seed=44)
    queries = make_queries(catalog, customers, tickets, n_per_customer=16, seed=45)
    print(f"   catalogo:  {len(catalog)} productos")
    print(f"   clientes:  {len(customers)} ({customers['segment'].value_counts().to_dict()})")
    print(f"   tickets:   {len(tickets):,} líneas, 8 semanas")
    print(f"   queries:   {len(queries):,}")
    print()

    print("2) Walk-forward eval (train weeks 1-6, eval weeks 7-8)...")
    res = walk_forward_eval(catalog, customers, tickets, queries,
                            train_until=6, top_k=20, blend_alpha=0.55, verbose=True)

    o = res["overall"]
    print("\n--- Resultado AGREGADO ---")
    print(f"   queries eval:         {o['n_eval']:,}")
    print(f"   MRR baseline:         {o['MRR_baseline']:.4f}")
    print(f"   MRR personalizado:    {o['MRR_personal']:.4f}  "
          f"(uplift {((o['MRR_personal']-o['MRR_baseline'])/max(o['MRR_baseline'],1e-9))*100:+.2f}%)")
    print(f"   NDCG@10 baseline:     {o['NDCG10_baseline']:.4f}")
    print(f"   NDCG@10 personalizado:{o['NDCG10_personal']:.4f}  "
          f"(uplift {((o['NDCG10_personal']-o['NDCG10_baseline'])/max(o['NDCG10_baseline'],1e-9))*100:+.2f}%)")
    print(f"   Guardrail -2% playbook: {'OK' if res['guardrail_passed'] else 'FAIL'}")

    print("\n--- Resultado POR SEGMENTO ---")
    seg = res["by_segment"].copy()
    seg["uplift_mrr_%"] = ((seg["mrr_pers"] - seg["mrr_base"]) /
                           seg["mrr_base"].replace(0, 1e-9)) * 100
    seg["uplift_ndcg_%"] = ((seg["ndcg_pers"] - seg["ndcg_base"]) /
                            seg["ndcg_base"].replace(0, 1e-9)) * 100
    cols = ["segment", "n", "mrr_base", "mrr_pers", "uplift_mrr_%", "ndcg_base",
            "ndcg_pers", "uplift_ndcg_%"]
    print(seg[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nTiempo total: {time.time()-t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
