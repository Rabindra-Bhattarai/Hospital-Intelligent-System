# Hospital Intelligence System

**A data-driven decision-support system for hospital bed occupancy, patient flow and staff allocation.**
Final-year dissertation, BSc (Hons) Computing, Coventry University (Softwarica College), 2026.

![Hospital network performance dashboard](Tableau/Dashboard/Hospital%20Network%20Performance.png)

This project takes four years (2021–2024) of operational data from a five-hospital network modelled on Nepal's Bagmati region and turns it into two things:

1. **A Tableau analytics suite** (7 dashboards, 20 sheets) for hospital administrators and regional health managers.
2. **A role-based web application** (Streamlit + MongoDB) where patients get plain-language estimates of length of stay and cost, and administrators manage accounts, bookings and live model accuracy.

Both are fed by one shared Python pipeline: data generation → cleaning → benchmarked KPIs → machine-learning models.

> **About the data:** the dataset is **synthetic**. Real patient records are protected, so the data was generated to reproduce the statistical patterns found in hospital-operations research (seasonal admission surges, severity-dependent length of stay, critical-care occupancy above general wards) without exposing any real person. The model results below show the pipeline and its evaluation, not real clinical accuracy.

---

## Highlights

| | |
|---|---|
| **Data** | About 500,000 records across 9 relational tables · 5 hospitals · 2021–2024 |
| **Benchmarks** | KPIs measured against WHO, NHS and Nepal Ministry of Health and Population standards |
| **BI** | 7 Tableau dashboards, 20 sheets |
| **Machine learning** | Random Forest models for occupancy, length of stay, cost, discharge outcome, staff overtime and readmission |
| **Engineering** | Docker Compose, automated tests (Streamlit `AppTest`), CI/CD on GitHub Actions publishing a container image |
| **Ethics** | Range-based predictions, a weak model kept out of patient view, salted password hashing, secrets kept in environment variables |

---

## Tableau dashboards

| Bed occupancy and patient flow | ER performance and staffing |
|---|---|
| ![Bed occupancy and flow](Tableau/Dashboard/Bed%20Occupancy%20and%20Flow.png) | ![ER performance and staffing crisis](Tableau/Dashboard/ER%20Performance%20and%20Staffing%20Crisis.png) |

| Length of stay and discharge outcome | Staffing pressure and ML risk |
|---|---|
| ![LOS and discharge outcome](Tableau/Dashboard/LOS%20and%20Discharge%20Outcome.png) | ![Staffing crisis and ML risk](Tableau/Dashboard/Staffing%20Crisis%20and%20ML%20Risk.png) |

| Readmission and ML predictions | Model feature importance |
|---|---|
| ![Readmission and ML predictions](Tableau/Dashboard/Readmission%20and%20ML%20Predictions.png) | ![ML model feature importance](Tableau/Dashboard/ML%20Model%20Feature%20Importance.png) |

All 20 individual sheets are in [`Tableau/Sheets`](Tableau/Sheets), and the packaged workbook is [`Thesis complete.twbx`](Tableau/Sheets/Thesis%20complete.twbx).

**What the dashboards show (on the synthetic data):** critical-care departments (Emergency, ICU, HDU, Burn Unit, NICU) average about **86% bed occupancy**, above the WHO 85% surge threshold, while general wards run near 71%. Critical admissions stay about **16.9 days** on average, more than double the 7-day benchmark used for comparison.

---

## How it works

```mermaid
flowchart LR
    G[generate_dataset.py<br/>synthetic 5-hospital data] --> C[data_cleaning.py<br/>clean and merge]
    C --> K[KPI scripts<br/>WHO / NHS / MoHP benchmarks<br/>kpi_alerts.py]
    C --> M[Model scripts<br/>Random Forest training]
    K --> T[Tableau suite<br/>7 dashboards, 20 sheets]
    M --> T
    C --> A[Hospital Intelligence System<br/>Streamlit + MongoDB]
    M --> A
    A --> P[Patients<br/>range-based estimates]
    A --> AD[Administrators<br/>accounts, bookings, model accuracy]
```

---

## Models

Trained with scikit-learn Random Forests. The Tableau-side models use a time-based split (train 2021–2023, test 2024).

| Model | Type | Result | How it is used |
|---|---|---|---|
| Bed occupancy | Regression | **R² 0.55** | Seasonal occupancy forecasts. Department type is the strongest driver. |
| Discharge outcome | Classification | **74.5% accuracy** | Strong on the majority "Recovered" class, weaker on rare outcomes. |
| Cost | Regression | R² 0.43, MAE about Rs 16,289 | Shown to patients as a **range**, never a single number |
| Length of stay | Regression | R² 0.28, MAE about 6.5 days | Shown to patients as a **range**, never a single number |
| Staff overtime | Classification | About 53.6% accuracy | Shown next to its own accuracy, so admins don't over-trust it |
| Readmission risk | Classification | 91.5% accuracy but **precision 0.08** | **Not shown to patients.** The high accuracy only reflects class imbalance. |

The readmission result is the most important lesson in the project: one accuracy figure is not enough to judge a model trained on imbalanced data. Reporting precision alongside accuracy is what exposed it.

---

## Repository layout

```
├── Raw_Data/                  synthetic dataset generator, data dictionary, ER relationships
├── Raw_data_outputs/          cleaned and KPI output tables
├── data_cleaning.py           cleaning and merging pipeline
├── kpi_*.py, kpi_alerts.py    benchmarked KPI tables and alerts
├── *_model.py                 occupancy, LOS, discharge, overtime and readmission models
├── Tableau/                   dashboard and sheet exports + packaged workbook (.twbx)
├── PatientSystem/             Streamlit web app (auth, patient estimates, admin views, tests)
├── docker-compose.yml         app + MongoDB
└── .github/workflows/         CI tests and Docker image publishing
```

---

## Run it

```bash
cd PatientSystem
pip install -r requirements.txt
python src/train_models.py     # first-time setup, about 30 seconds
streamlit run app.py
```

Or with Docker, from the repo root, with a `.env` file in place (see [`PatientSystem/README.md`](PatientSystem/README.md) for the variables):

```bash
docker compose up --build      # app on localhost:8501, plus MongoDB
```

---

## Tech stack

Python · pandas · NumPy · scikit-learn · Tableau · Streamlit · MongoDB · Docker · GitHub Actions

---

**Rabindra Bhattarai** · [LinkedIn](https://www.linkedin.com/in/rabindra-bhattarai-819b35283) · [GitHub](https://github.com/Rabindra-Bhattarai)

---

?? The full dissertation text is in [docs/DISSERTATION.md](docs/DISSERTATION.md).

