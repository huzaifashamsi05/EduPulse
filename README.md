# EduPulse — Student Success Intelligence

AI-powered early-intervention platform for academic advisors: EduPulse predicts a student's likely outcome — **Dropout / Enrolled / Graduate** — and explains *why*, so a human advisor can reach out before a struggle becomes a withdrawal. Built end-to-end as a solo capstone: ML pipeline → FastAPI backend → React frontend, with a Streamlit demo as the free-hosted front door onto the exact same trained model.

![Python](https://img.shields.io/badge/Python-000000?style=flat-square&logo=python&logoColor=3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-000000?style=flat-square&logo=fastapi&logoColor=009688)
![React](https://img.shields.io/badge/React_19-000000?style=flat-square&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-000000?style=flat-square&logo=vite&logoColor=646CFF)
![scikit-learn](https://img.shields.io/badge/scikit--learn-000000?style=flat-square&logo=scikitlearn&logoColor=F7931E)
![SHAP](https://img.shields.io/badge/SHAP-000000?style=flat-square&logo=python&logoColor=F7931E)
[![Live Demo](https://img.shields.io/badge/Live_Demo-000000?style=flat-square&logo=streamlit&logoColor=FF4B4B)](https://edupulse-jdthg5wprmx9tce4ghzkja.streamlit.app/)

**Live demo:** https://edupulse-jdthg5wprmx9tce4ghzkja.streamlit.app/

> ⚠️ EduPulse is a decision-support prototype for human academic advisors. It must never be used to automatically remove, penalize, rank, or discipline a student.

## Why it exists

Universities often have thousands of students and limited advising capacity, so by the time a student's struggle is obvious, intervention can come too late. EduPulse tests whether historical enrollment and academic-performance data can surface risk earlier — always as a signal for a human conversation, never as an automated verdict.

## What it does

- Predicts one of three outcomes (Dropout / Enrolled / Graduate) from 36 academic, demographic, and macroeconomic features
- Explains every prediction with SHAP, auto-selecting a Tree or Linear explainer depending on which model is currently deployed
- Serves live data end-to-end — the Dashboard and Students pages read from a precomputed sample roster, and Student Detail / New Prediction call the real `/predict` and `/explain` endpoints on every load and submit, with no hardcoded numbers in the UI
- Ships two front doors onto the same model: the original React dashboard (Dashboard, Students, Student Detail, New Prediction, Model Insights, About) and a Streamlit demo (Predict / Model Insights / About) for free, card-less public hosting

## Screenshots

| Predict a student (Streamlit demo) | Model Insights (React dashboard) |
|---|---|
| ![Predict page](docs/screenshots/screencapture-localhost-5173-predict-2026-09-02-22_08_58.png) | ![Model Insights page](docs/screenshots/screencapture-localhost-5173-insights-2026-09-02-22_09_12.png) |

More screenshots (Dashboard, Students, Student Detail, About) are in [`docs/screenshots/`](docs/screenshots).

## Model

Logistic Regression, Random Forest, and XGBoost were compared with 5-fold stratified cross-validation on the training split, and the final model was chosen by **macro-F1**, not raw accuracy — the dataset is imbalanced (~50% Graduate, ~32% Dropout, ~18% Enrolled), and accuracy alone would hide how badly a majority-class model under-serves the "Enrolled" class, arguably the group where early intervention matters most.

Currently deployed: **Logistic Regression**, selected on a near-tie with XGBoost (the two scored within ~0.0002 macro-F1 of each other during development — treated as an honest finding rather than hidden, since which one "wins" can flip with floating-point differences across machines).

| Metric (held-out test set) | Score |
|---|---|
| Accuracy | 74.1% |
| Macro-F1 | 0.707 |
| ROC-AUC (macro, one-vs-rest) | 0.892 |
| Majority-class baseline | 50.0% accuracy / 0.222 macro-F1 |

Trained on 4,424 records (3,096 train / 664 validation / 664 test) from the UCI *Predict Students' Dropout and Academic Success* dataset (DOI: 10.24432/C5MC89). Full methodology, the exact split, and dataset provenance are in the repo's own docs (`ml/data/SOURCE.md`, `docs/FINAL_REPORT.md`) — the numbers above come straight from `ml/reports/model_comparison_report.json`, the same file the Model Insights pages render live.

## Tech stack

- **ML pipeline:** scikit-learn, XGBoost, SHAP, pandas/NumPy, joblib — a single serialized `Pipeline` (preprocessing + model) so the backend never re-implements feature logic and can't drift out of sync with training
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** React 19 + Vite, React Router, Recharts
- **Demo:** Streamlit + Plotly, reusing the exact same `ml/src` feature and SHAP code as the backend — not a reimplementation

## Getting started

Prerequisites: Python 3.10+, Node.js 18+.

```bash
# 1. Clone and set up a virtual environment
git clone https://github.com/huzaifashamsi05/EduPulse.git
cd EduPulse
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Train the model (reproduces ml/artifacts/model_pipeline.joblib and the comparison report)
cd ml/src
python train.py
cd ../..

# 3. Generate the sample student roster used by the Dashboard/Students pages
cd backend
python scripts/generate_sample_students.py
```

**Run the full-stack app** (FastAPI backend + React frontend):

```bash
# Terminal 1 — from backend/
uvicorn app.main:app --reload --port 8000

# Terminal 2 — from frontend/
npm install
npm run dev
```

Open `http://localhost:5173`. Interactive API docs are at `http://127.0.0.1:8000/docs`.

**Or run the free-hosted Streamlit demo instead** (no Node.js needed, same trained pipeline):

```bash
streamlit run streamlit_app.py
```

## API (selected endpoints)

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Live prediction for one student (36-field JSON body) |
| POST | `/explain` | SHAP-based local feature contributions for one student |
| GET | `/model/insights` | Full model comparison, confusion matrix, feature importance |
| GET | `/students` | List/filter the sample student roster |
| GET | `/analytics/summary` | Dashboard aggregate stats |

Full endpoint list and request/response schemas: `backend/app/main.py` and `backend/app/schemas/prediction.py`, or the live `/docs` page above.

## Limitations

Test accuracy (~74%) and macro-F1 (~0.71) make this a useful decision-support signal, not a certainty. "Enrolled" is the hardest class to predict (fewest training examples). The model was trained on one historical dataset from one country's higher-education system, so it is not guaranteed to generalize elsewhere — predictions and explanations describe patterns in past data, not proof of causation, and are never a substitute for a human conversation with the student.

---
More of my work: [github.com/huzaifashamsi05](https://github.com/huzaifashamsi05) · [Portfolio](https://portfolio-showcase-api-server-gilt.vercel.app)
