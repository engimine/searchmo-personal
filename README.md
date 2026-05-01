# SearchMO Personal

> Capa de re-ranking personalizado plug-in para SearchMO (Mercadona Tech), compatible con la **Fase 4** que el playbook deja explícitamente abierta. Drop-in, drop-out, MIT.

---

## Por qué existe este repo

En la newsletter [Gemba](https://gemba.eu) de abril de 2026, José Ramón Pérez Agüera (CTO de Mercadona Tech) publicó el *SearchMO Playbook*: el viaje técnico de reemplazar Algolia con un motor propio (Tantivy + e5-small ONNX INT8 + CatBoost YetiRank, 4.358 productos, 4,4 M búsquedas/semana, 12 ms p50).

En el cierre, el playbook deja una pieza pendiente:

> *"Personalización: importance offline = 0%, aplazada a A/B testing en producción."*

Este repo es **una propuesta concreta y compatible** para esa Fase 4. No reemplaza nada del motor general. Se acopla **después** del CatBoost YetiRank sobre el top-K, con feature flag drop-in/drop-out y pass-through si el cliente no tiene perfil — riesgo de regresión = 0.

---

## Diseño en una línea

```
query → BM25 → semántico (e5) → fusión RRF → CatBoost YetiRank (top-K)
       └──► [ESTE REPO] re-ranker personal + filtro salud opt-in (top-K → top-N)
```

---

## Lo que SÍ hace

1. **Re-ranker personal** (Tier 1). GBDT pequeño (≤ 1 MB, < 1 ms inferencia) sobre el top-K post-CatBoost. 7 features derivadas del ticket histórico:
   - frecuencia de repeat-purchase, precio relativo al ticket medio, similitud léxica, estacionalidad personal, preferencia de marca / formato / segmento.
2. **Micro-capa de exclusión de alérgenos opt-in** (Tier 3 reducido). Consentimiento explícito separado (RGPD art. 9.2.a, no T&Cs). Para alergias graves: HARD exclusion, falso positivo > falso negativo.
3. **Compatible con todos los presupuestos del playbook** (latencia, RAM, walk-forward, IPW, guardrail −2%).

## Lo que NO hace en este envío

- No promueve ni penaliza productos por valor nutricional (alto sodio, alto azúcar, etc.) — eso requiere DPIA + comité médico.
- No infiere condiciones de salud por la cesta.
- No reemplaza ningún componente vuestro.

> En el repo hay prototipos adicionales (transición vital del hogar, capa nutricional con sugerencia de menú chef) pensados como exploración. **Quedan en apéndice. Ningún elemento de esos forma parte de la propuesta principal.**

---

## Quickstart (3 minutos)

```bash
git clone https://github.com/<owner>/searchmo-personal.git
cd searchmo-personal
pip install -r requirements.txt

# (1) Demo end-to-end por terminal: 3 personas, métricas walk-forward, guardrail
python scripts/run_demo_v2.py

# (2) App web interactiva (recomendado para probar el flujo)
python -m app.app
# abre http://127.0.0.1:5000
```

La app web sirve con `waitress` (estable en Windows, Linux y macOS) y arranca en ~4 s.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Ahora mismo: 12/12 tests pasando.

---

## Cumplimiento del CLAUDE.md (vuestros presupuestos no negociables)

| Restricción del playbook | Cumplimiento de este módulo |
|---|---|
| Latencia p99 < 15 ms | Capa añade ≤ 2 ms |
| RAM ≤ 100 MB | Módulo añade ≤ 5 MB |
| Sin GPU / Vector DB / SaaS | OK |
| Walk-forward por cliente y temporal | OK |
| IPW + 5% exploración | OK aplicado al re-ranker |
| Guardrail −2% sobre golden set | OK |
| Drop-in / drop-out con feature flag | OK |

---

## Indicios sobre catálogo real Mercadona

Catálogo: **4.358 productos** del dataset MIT [`datania/mercadona-catalog`](https://huggingface.co/datasets/datania/mercadona-catalog).

Tickets: **sintéticos** con dinámicas de grocery reales (lealtad, repeat-purchase, segmentación por hogar). 120 clientes, 8 semanas, evaluación walk-forward temporal.

| | Baseline (CatBoost simulado) | Personalizado | Uplift |
|---|---|---|---|
| MRR | 0,107 | 0,253 | **+136 %** |
| NDCG@10 | 0,131 | 0,267 | **+104 %** |
| Guardrail −2% | — | — | OK |

**Para qué sirven estos números:** demuestran que el pipeline está bien armado para enchufarse a vuestro golden set y a un A/B real. Lo único que importa es el A/B en producción.

---

## Compliance, RGPD y disclaimers

- Esto **no constituye consejo médico**. La capa opt-in respeta lo que el cliente declara, no diagnostica.
- Cualquier despliegue requiere **DPIA**, revisión por vuestro **DPO**, separación estricta de fines (no contaminación de telemetría general ni de marketing).
- La micro-capa de alérgenos solo actúa con consentimiento explícito separado (RGPD art. 9.2.a), revocable y portable.

---

## Estructura del repo

```
searchmo_personal/        Módulo Python
  catalog_loader.py       Catálogo real (datania/mercadona-catalog)
  baseline.py             BM25 vectorizado + TF-IDF + GBDT (CatBoost YetiRank simulado)
  features.py             7 features personales derivadas del ticket
  reranker.py             Re-ranker personal con blend α
  intent.py               Parser de queries en lenguaje natural
  health.py               Capa salud opt-in (HARD/SOFT/PROMOTE)
  chef.py                 Skill chef (apéndice, no parte del envío)
  life_event.py           Detector transición vital (apéndice)
  metrics.py              MRR, NDCG@10
  walk_forward.py         Evaluación temporal walk-forward
app/                      Mini app Flask + waitress
scripts/                  Demos por terminal
tests/                    pytest (12 tests pasando)
```

---

## Honestidad sobre las simulaciones

- El "semántico" usa **TF-IDF** en vez de **e5-small ONNX INT8**. Para el demo conceptual basta; en producción se sustituye por su pipeline ONNX.
- El "general ranker" usa **`HistGradientBoostingRegressor` de sklearn** como simulación funcional de **CatBoost YetiRank**. Mismo orden de magnitud de comportamiento, sin instalar CatBoost.
- Los tickets son sintéticos. El catálogo y la estructura de producto sí son reales.

El módulo **personal** y la capa **salud opt-in** son código completo; no necesitan sustitución para producción, solo conexión al pipeline real.

---

## Términos

- Licencia **MIT**, sin coste inicial.
- Si en A/B funciona, conversación de colaboración. Antes no.
- Esta propuesta es **una oferta personal**, no comercial.

---

## Autora

**María Jesús Puerta Angulo** — ingeniera de minas + IA · ganadora del NASA LunaRecycle Challenge.

- Web: [mariajesuspuertaangulo.com](https://www.mariajesuspuertaangulo.com)
- LinkedIn: [linkedin.com/in/mariajesuspuertaangulo](https://www.linkedin.com/in/mariajesuspuertaangulo/)

Si encaja, 15 minutos por videollamada. Si no, lo dejo en el repo por si os sirve.
