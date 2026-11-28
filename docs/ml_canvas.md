# Machine Learning Canvas — Telco Customer Churn Prediction

Riferimento: *The Machine Learning Canvas (Louis Dorard)*.

---

## 1. Value Proposition
* **Utente finale:** Team Marketing / Customer Retention di un operatore telecomunicazioni.
* **Obiettivo:** Identificare in anticipo i clienti ad alto rischio di abbandono (*churn*) per attivare campagne di retention mirate (es. sconti o offerte dedicate).
* **Valore:** Riduzione del tasso di abbandono e ottimizzazione del budget promozionale evitando incentivi inutili verso clienti fedeli.

## 2. Prediction Task
* **Tipo:** Classificazione binaria supervisionata.
* **Entità:** Singolo cliente (identificato da profilo contrattuale, servizi attivi e fatturazione).
* **Output:** Probabilità di churn $p \in [0, 1]$ e classe predetta (`Yes` / `No`).
* **Osservazione outcome:** Mensile (rinnovo o disdetta del contratto).

## 3. Decisions
* Se $p \ge 0.5$ (o soglia configurabile): cliente classificato ad alto rischio -> invio offerta di retention personalizzata.
* Se $p < 0.5$: nessuna azione promozionale straordinaria.

## 4. Impact Simulation
* **Valutazione offline:** Split stratificato train/validation/test; ottimizzazione su **ROC-AUC** e **F1-score / Recall** sulla classe positiva (`Churn = Yes`), poiché un falso negativo (cliente perso) costa più di un falso positivo (sconto offerto a un cliente fedele).
* **Baseline:** Classificatore dummy (classe maggioritaria) e Logistic Regression semplice.

## 5. Making Predictions
* **Modalità:** Inferenza on-demand (real-time) tramite REST API (FastAPI) e server MCP per interrogazione da agenti AI, più possibilità di scoring batch.
* **Latenza target:** $< 100\text{ ms}$ per singola predizione.

## 6. Data Sources
* Dataset pubblico *Telco Customer Churn* (~7.043 record, 21 colonne: dati demografici, servizi telefonici/internet, contratto e fatturazione).

## 7. Data Collection
* Estrazione iniziale da sorgente pubblica versionata tramite **DVC** (`data/raw/`).
* Aggiornamento periodico tramite log di produzione e feedback mensile sulle disdette reali.

## 8. Features
* **Demografiche:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
* **Account & Contratto:** `tenure` (mesi), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.
* **Servizi:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
* *Esclusione:* `customerID` (identificativo privo di potere predittivo, escluso dalle feature).

## 9. Building Models
* Pipeline `scikit-learn` con preprocessing deterministico (`ColumnTransformer`: imputazione + scaling numeriche + One-Hot Encoding categoriche) e classificatore (confronto tra Logistic Regression, Random Forest, Gradient Boosting tracciati su **MLflow**).
* Aggiornamento su rilevazione di *data drift* o degrado metriche.

## 10. Monitoring
* **Sistema:** Latenza, error rate, throughput tramite **Prometheus** e **Grafana** (+ load test con **Locust**).
* **Dati/Modello:** Monitoraggio del *data drift* sulle feature in ingresso tramite **Alibi Detect**.
