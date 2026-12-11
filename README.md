# Next-Quarter Financial Forecasting — Model Development & Company Dashboard

Forecasts next-quarter Turnover, EBIT and Profit After Tax for five listed Sri Lankan motor-sector companies (2001Q1–2025Q4), with a 12-candidate model comparison and a Streamlit dashboard.

## Folder layout (read in numbered order)

```
Financial_Forecasting_Project/
├── README.md
├── requirements.txt
│
├── 1_Data/                              Raw inputs
│   ├── SL_Auto_Sector_Quarterly_Panel_2001Q1_2025Q4.xlsx
│   └── macro_curated_18_2001_2025_wide.csv
│
├── 2_EDA/                               Step 1 - explore and clean the data
│   ├── Quarterly_Panel_Financial_EDA.ipynb
│   └── Financial_EDA_Output/            Charts/, Tables/, Reports/, cleaned datasets (.csv/.xlsx)
│
├── 3_Modelling_and_Dashboard/           Step 2 - model, then dashboard (run everything from here)
│   ├── FINAL_MODEL_READY_CLEANED_DATASET.csv         model input
│   ├── ultimate_financial_forecasting_pipeline.py    the pipeline (12 candidate models)
│   ├── Financial_Forecasting_Model_Development.ipynb executed notebook with all evidence
│   ├── ultimate_model_output/           pipeline results: tables/, plots/, models/, notebook_cache/, JSON
│   ├── dashboard/                       Forecast Intelligence (Streamlit)
│   └── .streamlit/config.toml
│
└── 4_Reports/                           Step 3 - read-only deliverables
    ├── Financial_Forecasting_Model_Development.html   notebook as a web page (no install needed)
    └── CHANGES_12_candidates.md                       what changed vs the 9-candidate version
```

**Why the pipeline, dataset, outputs and dashboard share one folder:** the dashboard finds `ultimate_model_output/`, the dataset and the pipeline as siblings of `dashboard/`, and the notebook reads the dataset from its working folder. Keeping them together means nothing needs configuring.

The pipeline's candidate grid has **12 models**: 9 machine-learning configurations (Ridge, Lasso, Random Forest, Extra Trees, HistGradientBoosting) and 3 per-company time-series models (SARIMA airline, damped ETS, basic structural model). The notebook checks that its copy of the pipeline is byte-identical to the `.py` file.

## 0 · Install

```bash
pip install -r requirements.txt
```

## 1 · Re-run the EDA (optional)

```bash
cd 2_EDA
jupyter lab Quarterly_Panel_Financial_EDA.ipynb     # reads ../1_Data/, writes Financial_EDA_Output/
```

## 2 · Run the model notebook / pipeline (optional)

```bash
cd 3_Modelling_and_Dashboard
jupyter lab Financial_Forecasting_Model_Development.ipynb   # Kernel -> Restart & Run All (~10-15 min)
# or just the pipeline:
python ultimate_financial_forecasting_pipeline.py
```

Set `USE_CACHE = True` in the notebook's first code cell to reuse the heavy experiments on later runs.

## 3 · Run the dashboard

```bash
cd 3_Modelling_and_Dashboard
streamlit run dashboard/app.py
```

The dashboard opens on the **Sector overview**. The left menu has three groups.

**Sector** (the research model, read from `ultimate_model_output/`)

| Page | What it answers |
|---|---|
| Sector overview | Sector KPIs; the selected model for Turnover, EBIT and PAT against its baseline (CV and test WAPE, Diebold–Mariano p-value, interval coverage); all five companies side by side; stacked sector revenue; the 2026Q1 forecast heat-map; sector shocks. Pick any company and click **Open analysis**. |
| Model evidence | Model selection (CV leaderboard of all 12 candidates), the test-window audit, benchmarks and significance tests (including the time-series candidates on the test window), uncertainty and interval coverage, explainability (feature and SHAP importance), and the tuning search and rolling re-selection stability. |
| Model lab | Driver sensitivity on the saved models, plus run lineage: output files, a zip download and an option to re-run the pipeline. |

**Company analysis** — choose the company in the sidebar (any of the five listed companies, or one you have uploaded) and switch between **Quarterly** and **Annual** views.

| Page | What it answers |
|---|---|
| Overview | Headline KPIs, financial-health score, revenue forecast, findings, risks and recommended actions. For listed companies, it also shows the research model's next-quarter forecast. Board report (PDF) and Excel workbook downloads. |
| Performance | Revenue and profit trends, margins, growth, the profit bridge and DuPont ROE analysis. |
| Financial health | Scorecard (profitability, liquidity, solvency, efficiency, growth), Altman Z'', leverage, working-capital days, and break-even / operating leverage. |
| Forecast | **Multi-horizon forecast:** eight methods backtested on the company's own history; the most accurate is used, its ranges come from its real past errors, and the leaderboard shows why it was chosen. **Research model · next quarter** (listed companies only): the panel model's 2026Q1 forecast with its 80% range, and its test-window track record for this company (WAPE against the baseline, direction accuracy, interval coverage). |
| Scenarios | Macro presets (upside, downside, 2022-type stress) or custom shocks, carried through to revenue, EBIT and net profit, with the estimated sensitivities and their significance shown. |
| Market & peers | Macro charts and data-quality flags (with an option to upload updated figures), and a peer benchmark against the other listed companies. |
| Data & settings | Edit values, change settings, export, add your own company, or remove an uploaded one. |

**Your data → Add your company**

1. Enter the company name and unit.
2. Choose the **data frequency** (Annual, Quarterly or Monthly), the financial-year end and the **forecast horizon**.
3. **Drag and drop** statements as Excel or CSV (one row per period, or line items in rows and periods in columns), or a text-based **annual-report PDF**. Several files are merged; for example, several annual reports build a history.
4. Review and edit what was read, then click **Run analysis**. The company is added to the sidebar selector next to the listed companies, and every company page works for it.

The Sri Lankan macro series (inflation, GDP growth, lending rate, LKR/USD, 2001–2025) and the listed motor-sector peer data are built in, so they do not need to be uploaded. A blank template is on the *Add your company* page, and two samples (DIMO annual and quarterly) let you try the workflow straight away.

## Notes on the data (read before presenting)

- The quarterly figures are derived from annual statements: margins are constant within each year, and turnover follows a common seasonal split. The notebook (§B.3, §F.4) quantifies the consequences.
- Some macro values look carried forward: the lending rate for 2019–2021 and the exchange rate for 2023–2025. Refresh them from Central Bank of Sri Lanka releases. The dashboard flags them and accepts an updated CSV.
- The listed-company pages, peer benchmarks and samples come from the same project dataset.
- All five companies' revenue jumps 3–5× in 2025Q1, consistent with the easing of vehicle-import restrictions that year. Backtests that include this shift produce wide upper forecast ranges, and the Forecast page says so.
