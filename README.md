# AI-Powered Telecom Customer Churn Analytics Platform

A single-page executive BI dashboard for telecom customer churn:
filters, KPIs, business-question-driven charts, a Random Forest churn
model, rule-based insights, an AI business analyst (Gemini), and
executive PDF/CSV export.

**Everything lives in one file — `app.py`.** No package, no internal
imports to manage. Point Streamlit at it and it runs.

Live sections (all functional):

| Section | What it does |
|---|---|
| 1. Header | Record count, last refreshed timestamp |
| 2. Filters | Gender, Contract, Internet Service, Payment Method, Senior Citizen, Tenure — instantly filter everything below |
| 3. KPIs | 8 cards: customers, churn rate, revenue, revenue lost, avg charges, avg tenure, high-risk customers, retention rate |
| 4. Charts | 6 Plotly charts incl. a Random Forest feature-importance chart |
| 5. Insights | 5 auto-generated, rule-based findings (no AI, fully deterministic) |
| 6. AI Analyst | Ask Gemini questions — it only ever sees aggregated KPIs/insights, never raw rows |
| 7. Downloads | Filtered CSV + executive PDF report |

---

## Quick Start (local)

```bash
git clone https://github.com/<rohitmhala>/<Telecom-Customer-Churn-Analytics-Using-AI
>.git
cd <Telecom-Customer-Churn-Analytics-Using-AI
>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# open .env and paste your Gemini API key
# (get one free at https://aistudio.google.com)

streamlit run app.py
```

The dataset is already included at `data/telecom_churn.csv` (7,043
rows, standard Telco Customer Churn schema). To use your own file,
replace it at the same path — if your column names differ, edit
`COLUMN_MAP` near the top of `app.py`.

The Random Forest model trains once on first run and is cached
(`@st.cache_resource`) for the rest of the session; a copy is also
saved to `models/churn_model.joblib` (that folder is git-ignored —
each deployment trains its own copy).

---

## Deploying to GitHub

```bash
git init
git add .
git commit -m "Initial commit: churn analytics platform"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

**Your `.env` file is git-ignored by default** (see `.gitignore`) —
double check it never gets committed. Only `.env.example` (no real
key inside) should be in the repo.

---

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (above).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, and set **Main file path** to `app.py`.
4. Before (or after) deploying, open **Settings → Secrets** on the app
   and paste:
   ```toml
   GEMINI_API_KEY = "your_actual_key_here"
   ```
   (Template at `.streamlit/secrets.toml.example` — copy its contents,
   don't upload the file itself.) `app.py` checks `st.secrets` as a
   fallback whenever the `GEMINI_API_KEY` environment variable isn't
   set, so no code changes are needed between local and cloud.
5. Click **Deploy**. First load will take a little longer while the
   model trains and caches.

---

## Project Structure

```
churn-analytics-platform/
├── app.py                          # everything: data, filters, model, KPIs, charts, AI, PDF
├── requirements.txt
├── data/telecom_churn.csv          # dataset
├── .streamlit/
│   ├── config.toml                 # theme
│   └── secrets.toml.example        # template for Streamlit Cloud secrets
├── .env.example                    # template for local GEMINI_API_KEY
├── .gitignore
├── LICENSE
├── README.md
└── ARCHITECTURE.md                 # data flow, design principles
```

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the data flow and design
rationale (why one file, caching strategy, how filters propagate).

## Tech Stack

- **Frontend:** Streamlit
- **Data/ML:** Pandas, NumPy, Scikit-learn (Random Forest), Joblib
- **Visualization:** Plotly
- **AI:** Gemini API (`google-genai` SDK, `gemini-flash-latest` by default)
- **Reporting:** ReportLab (PDF export)
- **Deployment:** Streamlit Community Cloud

## Notes on the AI Analyst

- Uses the current `google-genai` SDK (not the deprecated
  `google-generativeai` package).
- Defaults to the `gemini-flash-latest` alias, which auto-updates to
  the newest stable Flash release — no code changes needed as Google
  ships new versions. To pin a specific version instead, set
  `GEMINI_MODEL` in your `.env` or Streamlit secrets (e.g.
  `GEMINI_MODEL=gemini-2.5-flash`).
- If no API key is configured, that section shows a clear inline
  warning instead of crashing — the rest of the dashboard still works.
- **Never share your API key in chat, commit messages, or code.** If
  a key is ever exposed, regenerate it immediately in
  [Google AI Studio](https://aistudio.google.com).

## Status

All 7 sections are complete and have been validated against the real
7,043-row dataset (data pipeline, model training, KPI math, chart
inputs, and insight calculations all checked end-to-end).
