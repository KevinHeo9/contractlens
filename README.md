# ContractLens

**Exploring Deep Learning for Commercial Contract Clause Classification**  
Applied Deep Learning · Individual final project

ContractLens investigates classification of 16 business-relevant clause categories in LEDGAR (LexGLUE). The project compares TF-IDF logistic regression, a PyTorch BiLSTM, BERT and LegalBERT, and tests LLM-generated synthetic augmentation against matched real-example replay across three seeds. The public benchmark is drawn from SEC filings; no confidential company data are used.

## Research notebooks

Run notebooks 00–07 in order in Google Colab using a clean `MyDrive/ContractLens` workspace. Notebooks 03–06 use a GPU where available; 00–02 and 07 use CPU. Notebook 08 creates and verifies the locked CPU demonstration environment. Each notebook records its own settings and outputs. The lockfile below is for **inference and the demonstration**, not a guarantee of bitwise reproducibility of GPU training. Official test results are frozen; the same benchmark was previously explored, so this is not independent external validation.

Install [uv](https://docs.astral.sh/uv/). The locked environment targets Python 3.13 on x86-64 Linux and Windows.

Download `contractlens_demo.zip` from the [Academic Final Project release](https://github.com/KevinHeo9/contractlens/releases/tag/v1.0.0-academic). The archive contains the frozen model artifacts and is distributed separately from the Git repository because of its size. Do not modify or repackage the archive, as its SHA-256 hash is verified during model restoration.

The demonstration has been successfully verified in an isolated Linux CPU environment and a clean Windows GitHub checkout. Both live clause classification and the research results interface were tested. No GPU, API key, or additional model training is required.

## Run the demonstration from a checkout

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). This lock targets Python 3.13 on x86-64 Linux and Windows. Obtain the exact `contractlens_demo.zip` produced by Notebook 07 from the project author (in `MyDrive/ContractLens/deliverables`). It is kept out of Git because it contains large model weights. Access to the archive is required; the repository alone does not contain those weights. Do not substitute an arbitrary joblib file. Before sharing the archive, review upstream license and attribution requirements.

From the repository root:

```sh
uv sync --locked
uv run --locked python scripts/restore_models.py --archive /path/to/contractlens_demo.zip
uv run --locked python scripts/smoke_test.py
uv run --locked streamlit run app/app.py
```

Only the two model checkpoints are restored, and their hashes are checked. The app compares Balanced LR with LegalBERT and shows saved aggregate research results. No GPU, API key, training data or training is required for inference. `docs/reproducibility_check.txt` records the actual fresh-environment test. Windows browser and clean GitHub checkout verification are separate from the Colab test.

## Data and pretrained models

- [LexGLUE / LEDGAR dataset](https://huggingface.co/datasets/coastalcph/lex_glue) and [LexGLUE paper](https://arxiv.org/abs/2110.00976).
- [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased) and [BERT paper](https://arxiv.org/abs/1810.04805).
- [LEGAL-BERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased) and [LEGAL-BERT paper](https://arxiv.org/abs/2010.02559).
- Dataset and checkpoint revisions are recorded in the research configurations and notebooks. LLM-generated clauses and experimental conditions are documented in Notebook 05.

## Limitations

Single-label closed-set classification; exact-text deduplication does not establish contract-level independence. Full-data comparisons use one seed; augmentation uses three. Model probabilities are not calibrated, and long inputs may be truncated. This is an academic prototype, not legal advice. Do not enter confidential information.
