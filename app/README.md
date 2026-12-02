# ContractLens V2 — AI-powered contract intelligence

Research-only Streamlit demonstration of two frozen classifiers and held-out results across the 16 selected LEDGAR categories. No model training, external inference API, threshold adjustment, or test-set tuning occurs here. The inference module is unchanged from V1.

## Complete Windows bundle (recommended)

Extract all files and double-click `START_ContractLens.bat` at the bundle root. No manual copying is required. See `START_HERE.txt`.

## Upgrade an existing working Windows bundle (alternative)

1. Stop Streamlit with Ctrl+C in its PowerShell window.
2. Back up the existing `app` directory (or the files inside it). Extract the V2 update ZIP to a temporary directory. Copy the contents of its `app/` directory into the existing bundle's `app/` directory, replacing matching source files. Include `.streamlit/config.toml` and the new `dashboard.py`. Keep the existing `.venv`, `models/`, `data/`, and `results/` intact. If the update ZIP includes a `results/` directory, merge it into the existing bundle's `results/` (only supplemental aggregate files are supplied).
3. Open PowerShell from the existing `app/` folder, where `app.py` and `.venv` are located. Run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. A restart is needed to load the theme. If browser settings override the light theme, choose Light in Streamlit Settings. Existing compatible requirements are unchanged.

## Fresh bundle

Use Python 3.11 and a local virtual environment. From the `app/` directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Required artifacts (relative to the bundle root): `data/processed/dataset_config.json`, `models/baseline/balanced_logistic_regression.joblib`, `models/transformers/legalbert/best/`, and `results/final_evaluation/` (test results, class reports, policy JSON/CSV, audit, bootstrap summary and reliability figure). Set `CONTRACTLENS_ROOT` if these files live elsewhere. Set `CONTRACTLENS_CPU=1` to force CPU. Only load trusted local joblib files; the saved scikit-learn version is checked on load.

The V2 notebook optionally exports additional aggregate artifacts: reliability-bin counts, synthetic-length summary and validation augmentation summary. The original V1 demo bundle can still be used with the source-only patch; the app omits optional data rather than inventing values.

## Manual acceptance tests

1. Default Confidentiality example, Compare both, Classify clause: two actual model results, three probabilities per model, thresholds and review recommendation.
2. Select Termination, Payment, Intellectual property, and Arbitration in turn; click Classify each time. Editing text or changing the model must clear obsolete predictions. Test LegalBERT-only and Balanced LR-only modes.
3. Select Multi-topic and Out-of-scope stress tests; review is recommended regardless of probability for these *known examples*. This is not a general out-of-distribution detector.
4. Choose Custom clause and leave it blank; expect an input notice, no prediction. Try a long nonconfidential passage to verify the truncation warning. Verify CSV contains predicted categories/probabilities, not raw clause text.
5. Research results: switch leaderboard metric and class-report model; ensure all 16 classes are present. Reliability: inspect frozen thresholds, coverage, bin counts when supplied, and limitations.

Prediction thresholds are individually validated research policies. Additional disagreement, long-input and known-stress-case review flags are UI heuristics, not a validated combined policy. Do not enter confidential data. Not legal advice.
