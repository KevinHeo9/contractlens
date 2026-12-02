# ContractLens | AI-Powered Contract Intelligence

Applied deep learning research prototype for single-label commercial contract clause classification. The project compares traditional machine learning, a PyTorch BiLSTM, general BERT and LegalBERT, and examines synthetic augmentation and confidence-based review. It was motivated by contract automation in biopharmaceutical business processes; no company-internal documents are used.

## Research highlights

On 2,666 exact-text-cleaned held-out LEDGAR clauses across 16 selected categories, LegalBERT achieved 97.75% accuracy and 95.52% macro F1; balanced logistic regression achieved 96.14% accuracy and 93.67% macro F1. The exploratory paired row-bootstrap interval for the macro F1 difference was +0.60 to +3.14 percentage points. In the separate low-resource experiment, synthetic augmentation did not outperform matched real-data replay (target macro F1: 88.51% vs 89.90%, three seeds). These are descriptive results for the evaluated subset, not a guarantee on new contracts.

## Quick start (CPU, Windows or Linux; macOS subject to package availability)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. From a terminal:

```sh
git clone https://github.com/KevinHeo9/contractlens.git
cd contractlens
uv sync --locked
```

Download `contractlens_frozen_models.zip` from the repository's [Releases page](https://github.com/KevinHeo9/contractlens/releases) (release tag `v2.0.0`). For a private repository, sign in with an authorized account. Put the downloaded ZIP in the repository root, then run:

```sh
uv run --locked python scripts/artifacts.py --archive contractlens_frozen_models.zip
uv run --locked python scripts/smoke_test.py
uv run --locked streamlit run app/app.py
```

Open http://localhost:8501. Stop the server with Ctrl+C. The first environment installation and download require internet access. Inference is local; no API key or GPU is needed. The app uses the frozen LegalBERT and Balanced LR models, not a remote LLM. `artifacts_manifest.json` records SHA-256 hashes; the restore script refuses unverified or modified model files. Only deserialize the joblib file distributed by the trusted project author.

## Repository guide

- `notebooks/`: chronological research and evaluation notebooks, with Colab execution records.
- `app/`: V2 Streamlit interface and inference/dashboard modules.
- `data/processed/dataset_config.json`: original label mapping and development configuration (not raw data).
- `results/final_evaluation/`: frozen aggregate tables, calibration diagram and evaluation protocol.
- `scripts/`: artifact restoration and CPU regression checks.
- `tests/frozen_reference.json`: 16 public benchmark regression examples and frozen probabilities, used only to check inference consistency, not as an additional performance estimate.
- `pyproject.toml`, `uv.lock`, `.python-version`: locked Python 3.11 CPU application environment.

## Reproduce the research (Google Colab)

Run the original notebooks in order, using Google Drive at `/content/drive/MyDrive/ContractLens`. The development notebooks create processed data and models, so use a separate Drive copy or back up frozen artifacts first; do not overwrite the submitted results. The training environment is the original Colab GPU environment, not the CPU application lockfile. Notebook 01 inspects LEDGAR; 02 prepares the 16-class subset and trains the LR baselines; 03 implements and trains the BiLSTM; 04 fine-tunes BERT and LegalBERT; 05 runs the controlled low-resource augmentation study (three arms, three seeds); 06 evaluates frozen checkpoints on held-out data; 07 and 07B build and validate the Streamlit application; 07C packages the Windows demo. The final packaging notebook creates the locked repository and release asset. Refer to the executed notebooks for hyperparameters, environment output and actual experiment history. The Phase 05 review placeholder must be corrected honestly before a fresh run: detailed human quality review was not documented before the original training. Preserve the original 80 examples and the recorded zero rejections for replication; do not present a retrospective review as prior review.

The original full-data experiments used one training seed; the augmentation experiment reused one synthetic corpus across three seeds. Hardware and package differences can affect floating-point values and training reproducibility. The locked CPU smoke test checks label agreement and a probability tolerance, not exact replication of GPU training. The deployment package includes only the two app models; other checkpoints must be reproduced by the research notebooks or accessed from the author's saved research artifacts.

## Data and references

- LexGLUE / LEDGAR: https://huggingface.co/datasets/coastalcph/lex_glue (configuration `ledgar`); benchmark paper: https://arxiv.org/abs/2110.00976
- BERT: https://arxiv.org/abs/1810.04805
- LegalBERT: https://huggingface.co/nlpaueb/legal-bert-base-uncased ; paper https://arxiv.org/abs/2010.02559
- Synthetic examples: ChatGPT-generated, stored in the augmentation notebook; no paid inference API was used.

## Limitations and responsible use

Exact-text filtering is not contract-level or near-duplicate independence. The task covers only 16 categories and assumes a single label; the UI cannot reliably detect all out-of-scope or multi-topic inputs. Indemnity remains difficult to distinguish from Indemnifications. Synthetic clauses were much shorter than real target clauses, and detailed human review was not documented before training. LegalBERT truncates input to 384 tokens including special tokens. Confidence thresholds were selected on validation data and frozen before testing; they are not guarantees of legal correctness. This is a research demonstration, not legal advice. Do not enter confidential text.
