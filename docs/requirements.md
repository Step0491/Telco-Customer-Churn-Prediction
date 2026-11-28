# Requirements Engineering & AI Act Assessment

## 1. Requisiti sui Dati (Data Requirements)
* **Quantità:** Almeno 5.000 record storici completi per garantire convergenza e validazione stratificata.
* **Qualità:**
  * Assenza di duplicati su `customerID`.
  * Tipi corretti: `TotalCharges` convertito a numerico (gestione stringhe vuote per clienti con `tenure = 0`).
  * Valori nei range attesi (`tenure >= 0`, `MonthlyCharges > 0`, categorie valide).
  * Controlli automatizzati tramite **Great Expectations** e **Deepchecks**.

## 2. Target Quantitativi (Functional Requirements)
* **FR-1 (Performance modello):** Il modello candidato in produzione deve superare la baseline dummy e raggiungere almeno `ROC-AUC >= 0.80` e `Recall >= 0.70` sulla classe `Churn = Yes` sul test set hold-out.
* **FR-2 (API REST):** Il servizio FastAPI deve esporre almeno `GET /health` e `POST /predict` con validazione rigorosa degli input (Pydantic) e documentazione OpenAPI.
* **FR-3 (MCP Server):** Il modello deve essere interrogabile tramite Model Context Protocol (MCP) esponendo tool dedicati alla predizione e alle informazioni del modello.

## 3. Requisiti Non Funzionali (Quality Requirements)
* **NFR-1 (Riproducibilità):** Ambiente bloccato con `uv.lock`, dati versionati con DVC, esperimenti e modelli tracciati in MLflow Model Registry.
* **NFR-2 (Latenza):** Tempo di risposta medio dell'endpoint `/predict` inferiore a 100 ms sotto carico moderato.
* **NFR-3 (Manutenibilità & QA):** Codice formattato e verificato con `ruff`, copertura di test unitari, di integrazione e comportamentali/invarianti con `pytest`.
* **NFR-4 (Explainability):** Supporto alla spiegabilità tramite modello interpretabile o estrazione dell'importanza delle feature principali per la decisione.
* **NFR-5 (Fairness & Privacy):** Monitoraggio di eventuali bias su attributi sensibili (`gender`, `SeniorCitizen`) e rimozione di identificativi diretti (`customerID`) in fase di training/inferenza (allineamento GDPR - minimizzazione dei dati).

## 4. Classificazione EU AI Act (Regulation EU 2024/1689)
* **Livello di rischio:** **Minimal Risk** (Rischio Minimo).
* **Motivazione:** Il sistema supporta decisioni commerciali/marketing interne (offerte di retention) e non ricade nei casi proibiti né nei settori *High Risk* (salute, credito, selezione personale, giustizia, infrastrutture critiche).
* **Obblighi applicati volontariamente:** Trasparenza verso gli operatori interni tramite Model Card / Dataset Card, logging delle predizioni e controllo qualità continuo.
