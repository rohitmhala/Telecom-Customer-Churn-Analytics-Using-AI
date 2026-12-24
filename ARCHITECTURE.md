# Project Architecture

## Folder Structure

```
churn-analytics-platform/
├── app.py                     # Everything lives here — single-file app
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
├── .env.example                # Template for GEMINI_API_KEY
├── .gitignore
├── .streamlit/
│   └── config.toml            # Minimal light theme, no telemetry
└── data/
    └── telecom_churn.csv      # dataset (already included)
```

## Why one file

You asked for one combined file you can point Streamlit at directly —
no package imports, no path issues when deploying to Streamlit
Community Cloud. `app.py` is the entire app: data loading/cleaning,
filters, KPIs, charts, insights, AI, and PDF export all live in this
single file, organized top-to-bottom with clearly commented sections
(`# === SECTION N ===`) matching the dashboard's visual layout.

## Design Principles

- **Single scrolling page.** Sections render top-to-bottom in
  execution order — no multipage app, no sidebar navigation.
- **One-way data flow.** `get_clean_data()` is the single source of
  truth, loaded and cached once. Section 2 (Filters) subsets it into
  `df_filtered`; every section after that (KPIs, charts, insights, AI,
  downloads) reads only from `df_filtered` — never from raw data.
- **Caching.** `st.cache_data` wraps the load/clean pipeline so the
  CSV is parsed once per session, not on every filter change.
  `st.cache_resource` will wrap the trained Random Forest model
  (added in the model step) so it isn't retrained on every rerun.
- **No AI in Section 5.** Business Insights are pure pandas/numpy
  aggregations — deterministic, reproducible, no API calls. AI is
  isolated to Section 6, and only ever receives aggregated summaries,
  never the raw dataset.
- **Graceful degradation.** If the dataset is missing or the Gemini
  key isn't set, the app still renders with a clear inline warning
  instead of crashing.

## Data Flow

```
data/telecom_churn.csv
      │
      ▼
get_clean_data()   [st.cache_data]
      │  standardize columns → handle missing values →
      │  fix dtypes → engineer features → validate
      ▼
   df  (clean, full dataset — 7,043 rows)
      │
      ▼
SECTION 2: Filters (Gender, Contract, Internet Service,
Payment Method, Senior Citizen, Tenure slider)
      │
      ▼
   df_filtered
      │
      ├──► SECTION 3: 8 KPI cards
      ├──► SECTION 4: 6 Plotly charts (+ Random Forest predictions
      │                for High Risk Customers / Feature Importance)
      ├──► SECTION 5: 5 rule-based business insights
      ├──► SECTION 6: Gemini AI analyst (aggregated context only)
      └──► SECTION 7: CSV + PDF downloads
```

## Verified So Far

- Real dataset (7,043 rows, standard Telco schema) loads and cleans
  with zero remaining nulls; the 11 blank `TotalCharges` rows (all
  zero-tenure customers) are correctly backfilled.
- Filters default to "all selected" (no-op on load) and correctly
  narrow the dataframe — validated against a realistic segment
  (Female, month-to-month, fiber, 0-12 mo tenure → 479 customers,
  72.2% churn).

## Next Steps (pending your approval)

1. Random Forest model: train on `df` (not `df_filtered`, so the
   model doesn't shrink with filters), cache with
   `st.cache_resource`, save to `models/churn_model.joblib`, predict
   churn probability on `df_filtered` for the "High Risk Customers"
   KPI and feature-importance chart.
2. 8 KPI cards (Section 3).
3. 6 Plotly charts (Section 4).
4. 5 rule-based business insights (Section 5).
5. Gemini AI business analyst (Section 6).
6. CSV + PDF export (Section 7).

All of the above will be added directly into `app.py`, keeping it a
single runnable file.
