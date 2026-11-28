# Telco Customer Churn Prediction

Progetto per il corso **Software Engineering for AI-enabled Systems** (SE4AI).
L'obiettivo è progettare, sviluppare, testare, esporre e monitorare una pipeline ML end-to-end per la predizione dell'abbandono dei clienti (*Customer Churn*) nel settore telecomunicazioni.

## Struttura del progetto (Cookiecutter Data Science)

```text
├── data/               <- Dati (raw, interim, processed, external) tracciati con DVC
├── docs/               <- ML Canvas, requisiti, Model Card e Dataset Card
├── models/             <- Modelli serializzati e metriche
├── notebooks/          <- Notebook esplorativi
├── reports/            <- Grafici e report di analisi
├── telco_churn/        <- Package sorgente Python
│   ├── config.py       <- Configurazioni e percorsi
│   ├── dataset.py      <- Download e pulizia dataset
│   ├── features.py     <- Feature engineering
│   ├── modeling/       <- Training (train.py) e inferenza (predict.py)
│   └── plots.py        <- Visualizzazioni
├── tests/              <- Test automatici (Pytest)
├── pyproject.toml      <- Dipendenze e configurazione tool (uv, ruff, pytest)
└── uv.lock             <- Lockfile per riproducibilità ambiente
```

## Setup rapido

```bash
# Crea e sincronizza il virtual environment con uv
uv sync

# Esegui linting e test
uv run ruff check .
uv run pytest
```
