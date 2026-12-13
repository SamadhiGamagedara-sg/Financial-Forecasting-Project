# Change log: 9 → 12 candidate models

**What changed:** three classical time-series models were added to the pipeline's candidate set. Nothing else in the modelling changed: the data, the 102 features, the targets, the splits and folds, the baselines, the guardrail, the selection weights, the intervals and the company flow are all the same as before.

**Result:** none of the selected models changed.

| Target | Selected before | Selected now | CV WAPE | Test WAPE | DM p (test) |
|---|---|---|---|---|---|
| Turnover | Lasso (α = 0.01) | **Lasso (α = 0.01)** | 9.60 % | 23.91 % | 0.320 |
| EBIT | Extra Trees | **Extra Trees** | 12.98 % | 29.25 % | 0.038 |
| PAT | Extra Trees | **Extra Trees** | 14.71 % | 39.86 % | 0.007 |

The 2026Q1 forecasts are identical to the previous version, and so are the permutation-importance and SHAP rankings.

---

## 1. The three new candidates

Each model is fitted separately for each company on that company's own series. Turnover and EBIT are modelled in logs; PAT is modelled in levels (÷1e3), because it is negative in 32 quarters.

| Name | Specification | Family | Why it suits this data |
|---|---|---|---|
| SARIMA | (0,1,1)(0,1,1)₄, the "airline" model | Box–Jenkins ARIMA | The standard model for a seasonal quarterly series whose log level is I(1) (§B.5) |
| ETS | (A, A_d, A), additive damped-trend Holt–Winters | Exponential smoothing | Damping stops the trend from extrapolating breaks such as 2022 and 2025 |
| BSM | Local linear trend + stochastic quarterly seasonal (Harvey) | Structural state space | Separates trend and seasonal components explicitly |

**Protocol (same information set as the ML models):** the parameters are estimated only on observations up to the last training target quarter. The model is then run forward with those parameters fixed, so the forecast for origin *t* uses observations up to *t* only. It follows the same rule as the features, and it is the same method as the §F.1 test benchmarks. The optimiser runs for up to 200 iterations, because statsmodels' default of 50 left 55 of 270 damped-ETS fits unconverged.

## 2. Files changed

| File | Change |
|---|---|
| `ultimate_financial_forecasting_pipeline.py` | statsmodels imports and `TS_KINDS`; 3 candidates in `candidate_grid()`; new `build_ts_model()` and `ts_predict()`; `fit_predict()` and `fit_full_predict()` route the new types to `ts_predict()`; `permutation_importance_table()` skips them (they use no features); `metadata.json` lists the candidates; wording "ML model" → "candidate" in the selection reason and the summary text. |
| `Financial_Forecasting_Model_Development.ipynb` / `.html` | Pipeline cells re-synced (byte-identical check: **True**). New §D.2a: convergence and look-ahead audit. §F.1: the three candidates on the test window plus a reproduction check. §J: "best classical" now includes BSM. D.2 chart: time-series candidates shown in their own colour, labelled by their specification. Setup cell: joblib runs sequentially (see §5). Every sentence or number that changed was updated: executive summary, C.1, C.3, C.9–C.12, E, F.1, F.5, F.7, G, J verdict, K.1 (new finding 7), K.3. |
| `dashboard/fi/sector_pages.py` | Leaderboard colours and a candidate-count note; readable labels for SARIMA/ETS/BSM; the Benchmarks tab shows the three candidates on the test window; the Model lab loads the *selected* model's file (it previously took the first file whose name started with the target) and explains when a time-series model has no drivers; the explainability, tuning-stability and lineage text now follow the results. |
| `README.md` | 12 candidates described; backup folder listed. |

## 3. What changed in the results narrative

- **Rolling re-selection (§F.5).** The old text said "EBIT selects Extra Trees in **every** year". With 12 candidates this is no longer true: EBIT picks Extra Trees in 2021–2023 and the damped ETS in 2024–2025, once the crisis years are inside the CV folds. Turnover's yearly re-selection now gets 20.32 % (was 20.72 %), level with the baseline's 20.49 %. The text in the executive summary, §F.5, §J and the dashboard was corrected.
- **Best classical model on test, Turnover:** BSM 21.27 % (was SARIMA 21.41 %).
- **Guardrail:** Turnover now has 5 eligible configurations (ETS added) and PAT has 9 (all three added). Selection scores therefore changed: Turnover 0.412 → 0.370 and PAT 0.175 → 0.139. The winner did not change.

## 4. Verification evidence (all in the notebook)

1. **Byte-identical pipeline cells:** `True` (cell after C.15).
2. **Convergence (§D.2a):** 449 of 450 maximum-likelihood fits converge. The single flagged fit (EBIT · SARIMA · SAML · 2016Q4) has the same log-likelihood (37.6165) and parameters as a Nelder–Mead refit, so it is at the optimum.
3. **No look-ahead (§D.2a):** multiplying every observation after an origin by 7 leaves that origin's forecasts unchanged, for all 3 models × 3 targets.
4. **Correct implementation (§F.1):** the SARIMA candidate reproduces the SARIMA test benchmark **exactly**. ETS differs by a median 0.0–0.35 % per forecast (at most 0.14 pp of WAPE), because the candidate is fitted to convergence.
5. **Dashboard:** all 11 pages open without errors. The time-series branches (Model lab, explainability) were tested headlessly with a time-series model selected.

## 5. Things to know for the panel

- **Library-version drift (not caused by this change).** The original notebook was executed with scikit-learn 1.9.1; this PC has 1.8.0. Re-running the *original* 9-candidate pipeline here already moves the tree-model numbers slightly (EBIT test WAPE 29.26 → 29.25 %, DM p 0.039 → 0.038, EBIT 80 % coverage 70 → 71 %). The selections are identical.
- **Disclosure.** SARIMA and ETS were reported as test benchmarks before they were added as candidates. Selection uses development-period CV only, so no test information enters it (K.1, finding 7).
- **Why SARIMA is not suitable here: a good viva point.** Refitted through 2025Q4, the airline model forecasts Turnover +500–700 % for 2026Q1 for four companies (COLO +611 %, identical when computed directly in statsmodels). Its seasonal differencing copies the one-off 2024Q4 → 2025Q1 import-liberalisation jump (×5.1 for COLO) into next year. This shows why the CV selection and the guardrail matter.
- **E.2 table:** Turnover "CV gain" shows `-0.00`. It is a floating-point difference of about 2×10⁻¹⁵ between two identical configurations, meaning zero.
- **scikit-learn 1.8 warning (setup cell).** On Python < 3.14, scikit-learn 1.8's worker threads call `warnings.resetwarnings()` on the process-wide filter list (`sklearn/utils/parallel.py`). As a result, a harmless "`delayed` should be used with `Parallel`" notice can leak out of the multi-threaded Random Forest and Extra Trees fits, sometimes thousands of times. Because the filters are wiped at random, other warnings can leak too, including pandas deprecation notices the pipeline normally ignores. The notebook's setup cell therefore runs joblib sequentially (`parallel_config(backend="sequential")`), which removes the race. Tested on this panel, it is just as fast (6.2 s vs 6.4 s), and the forest results are identical to 10 decimal places, because tree seeds do not depend on `n_jobs`. The race is unrelated to the new candidates (the ML-only tuning cell was affected too) and does not affect any result. The pipeline script itself is unchanged in this respect.
- **How the notebook was executed here.** The Claude desktop app blocks the ZeroMQ sockets that Jupyter kernels use, so the notebook was executed top to bottom in one in-process IPython shell with the same cell order and outputs. On your own machine, *Kernel → Restart & Run All* works as usual (≈ 10 minutes).

## 6. Rolling back

`_backup_9_candidates/` in the original project folder holds the previous pipeline, notebook, HTML, outputs and dashboard.
