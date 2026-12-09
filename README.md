# Telco Customer Churn Prediction

Progetto per il corso **Software Engineering for AI-enabled Systems** (SE4AI — M.Sc. Computer Science, Università degli Studi di Bari Aldo Moro).

L'obiettivo del sistema è predire il rischio di abbandono (*Customer Churn*) di clienti nel settore telecomunicazioni attraverso una pipeline ML riproducibile, validata, esposta sia via REST/RPC API (**FastAPI**) che via **Model Context Protocol (MCP)**, containerizzata e monitorata in produzione.

---

## Quick Start

```bash
# 1. Crea e sincronizza l'ambiente Python con uv
uv sync

# 2. Esegui la pipeline riproducibile (download, pulizia, split, training + MLflow)
uv run dvc repro

# 3. Esegui linting e suite di test (unitari, QA, behavioral, API, MCP, drift)
uv run ruff check .
uv run pytest -v

# 4. Avvia l'API FastAPI in locale
uv run uvicorn telco_churn.api.app:app --host 0.0.0.0 --port 8000

# 5. Avvia lo stack completo (API + Prometheus + Grafana) con Docker Compose
docker compose up --build
```

---

## Milestones del Corso

### M1 — Inception
* Strutturazione del repository secondo il template **Cookiecutter Data Science** gestito con `uv` ([pyproject.toml](pyproject.toml), [uv.lock](uv.lock)).
* Redazione del **Machine Learning Canvas** ([docs/ml_canvas.md](docs/ml_canvas.md)).
* Analisi dei requisiti funzionali, non funzionali, sui dati e classificazione **EU AI Act** (*Minimal Risk*) ([docs/requirements.md](docs/requirements.md)).

### M2 — Reproducibility
* Sviluppo modulare secondo **GitHub Flow** (branch dedicati per milestone con merge su `main`).
* Versioning dati e pipeline dichiarativa con **DVC** ([dvc.yaml](dvc.yaml), [dvc.lock](dvc.lock)): il dataset viene scaricato e preparato deterministicamente via `uv run dvc repro` e tracciato tramite cache DVC locale *(nota: il remote DagsHub non è stato collegato poiché le nuove registrazioni su `dagshub.com` risultavano temporaneamente chiuse al momento dello sviluppo; l'intera pipeline rimane comunque riproducibile da zero con un singolo comando)*.
* Experiment tracking e Model Registry (`@champion`) con **MLflow 3.x** ([telco_churn/modeling/train.py](telco_churn/modeling/train.py)).
* Orchestrazione della pipeline end-to-end con **Prefect** ([telco_churn/pipeline.py](telco_churn/pipeline.py)).

### M3 — Quality Assurance (QA)
* Analisi statica e formattazione con **Ruff** ([pyproject.toml](pyproject.toml)).
* Validazione dati con **Great Expectations** e controlli di integrità/fairness per sottogruppi ([telco_churn/validation.py](telco_churn/validation.py), [tests/test_validation.py](tests/test_validation.py)).
* Test unitari sul preprocessing ([tests/test_dataset.py](tests/test_dataset.py)) e test comportamentali/invarianti su `pytest` ([tests/test_behavioral.py](tests/test_behavioral.py)).

### M4 — API & MCP
* Documentazione artefatti: **Model Card** ([docs/model_card.md](docs/model_card.md)) e **Dataset Card** ([docs/dataset_card.md](docs/dataset_card.md)).
* Web API **FastAPI** con validazione Pydantic, OpenAPI/Swagger, endpoint REST (`/predict`, `/predict/batch`), RPC-style (`/churn.predict`) e `/health` ([telco_churn/api/app.py](telco_churn/api/app.py), [telco_churn/api/schemas.py](telco_churn/api/schemas.py)).
* Server **MCP** (`MCPServer` / `mcp` Python SDK) con tool `predict_customer_churn` e `get_model_summary` ([telco_churn/mcp_server.py](telco_churn/mcp_server.py)).
* Test di integrazione API e MCP ([tests/test_api.py](tests/test_api.py)).

### M5 — Deployment
* Containerizzazione dell'API di inferenza con **Docker** ([Dockerfile](Dockerfile), [.dockerignore](.dockerignore)).
* Orchestrazione multi-servizio (API + Prometheus + Grafana) con **Docker Compose** ([docker-compose.yml](docker-compose.yml)).
* Workflow di **CI/CD** su **GitHub Actions** per lint, test automatici e build dell'immagine Docker ([.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)).

### M6 — Monitoring
* Esposizione metriche applicative e di inferenza su `/metrics` per **Prometheus** ([monitoring/prometheus/prometheus.yml](monitoring/prometheus/prometheus.yml)).
* Provisioning automatico datasource e dashboard **Grafana** ([monitoring/grafana/provisioning/dashboards/telco_churn.json](monitoring/grafana/provisioning/dashboards/telco_churn.json)).
* Load testing con **Locust** ([monitoring/locustfile.py](monitoring/locustfile.py)).
* Rilevamento statistico del *data drift* su feature numeriche e categoriche (test KS + Chi-quadro) ([telco_churn/monitoring/drift.py](telco_churn/monitoring/drift.py), [tests/test_monitoring.py](tests/test_monitoring.py)).
