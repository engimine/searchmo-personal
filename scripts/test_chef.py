"""Test rapido del chef sobre catalogo real, sin tickets ni baseline."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from searchmo_personal import (  # noqa: E402
    load_real_catalog, add_medical_tags,
    HealthProfile, suggest_weekly_menu, render_menu_text,
)


def main() -> int:
    t0 = time.time()
    print("Cargando catalogo real...")
    catalog = load_real_catalog()
    catalog = add_medical_tags(catalog)
    print(f"Productos: {len(catalog)}  (carga + tags: {time.time()-t0:.1f} s)")
    print()

    # Cliente celiaco con hipertension y alergia frutos secos
    hp_c = HealthProfile(
        customer_id=11, opt_in=True,
        conditions=["hipertension", "celiaquia"],
        allergens=["frutos_secos"],
    )
    print("=== Cliente C: celiaca + hipertensa + alergia frutos secos ===")
    menu = suggest_weekly_menu(catalog, hp_c)
    print(render_menu_text(menu))
    print()

    # Cliente vegano sin condiciones
    hp_v = HealthProfile(
        customer_id=99, opt_in=True,
        conditions=[],
        allergens=[],
        diet="vegano",
    )
    print("\n=== Cliente Vegano ===")
    menu_v = suggest_weekly_menu(catalog, hp_v)
    print(render_menu_text(menu_v))
    print()

    # Cliente sin opt-in (deberia devolver el menu completo sin filtros)
    hp_n = HealthProfile(customer_id=42, opt_in=False)
    print("\n=== Cliente sin opt-in ===")
    menu_n = suggest_weekly_menu(catalog, hp_n)
    print(render_menu_text(menu_n))

    print(f"\nTiempo total: {time.time()-t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
