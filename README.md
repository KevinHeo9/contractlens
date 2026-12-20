# ContractLens

## Exploring Deep Learning for Commercial Contract Clause Classification

**Dongwoo (Kevin) Heo | Columbia University | Applied Deep Learning and AI | Fall 2026**

ContractLens is an individual graduate research project investigating the classification of 16 business-relevant contract clause categories in LEDGAR (LexGLUE).

The project compares traditional TF-IDF logistic regression, a PyTorch bidirectional LSTM, BERT, and LEGAL-BERT. It also examines LLM-generated synthetic training data against matched real-example replay across three random seeds.

The research was motivated by experience with AI-assisted contract master automation in the biopharmaceutical industry. Only public data and synthetic clauses were used; no confidential company documents were included.

## Research questions

1. How do traditional lexical classifiers, recurrent neural networks, and Transformer encoders compare?
2. Does a legal-domain pretrained encoder outperform a general-purpose encoder under a comparable fine-tuning protocol?
3. Does synthetic data augmentation improve low-resource classification beyond repeating real examples?

## Key findings

- Balanced Logistic Regression and LEGAL-BERT both achieved a test Macro F1 of 93.77%, rounded to two decimal places.
- LEGAL-BERT outperformed BERT by approximately 1.69 percentage points in test Macro F1.
- Synthetic augmentation improved mean target-category test Macro F1 by approximately 0.56 percentage points relative to matched real-example replay, although the effect varied across seeds and categories.
- High benchmark performance did not guarantee reliable predictions for out-of-domain inputs.

The common cleaned test set contains 2,666 clauses across 16 categories.

## Research notebooks

| Notebook | Purpose |
|---|---|
| 00_Project_Setup.ipynb | Research design and environment setup |
| 01_Data_Exploration.ipynb | Dataset exploration and preprocessing |
| 02_Baseline_Model.ipynb | TF-IDF logistic regression baselines |
| 03_LSTM_Model.ipynb | PyTorch BiLSTM implementation and training |
| 04_Transformer_Models.ipynb | BERT and LEGAL-BERT fine-tuning |
| 05_Synthetic_Data.ipynb | Controlled synthetic augmentation experiments |
| 06_Model_Evaluation.ipynb | Frozen-model evaluation and error analysis |
| 07_Streamlit_Demonstration.ipynb | Interactive research demonstration |
| 08_Repository_uv_Reproducibility.ipynb | Locked CPU environment and reproducibility checks |

The notebooks contain executed outputs, experimental settings, visualizations, and research notes.

To reproduce the research workflow, run notebooks 00–07 in order in Google Colab using a clean MyDrive/ContractLens workspace. GPU acceleration is recommended for notebooks 03–06. Notebook 08 creates and verifies the locked CPU demonstration environment.

The official test results are frozen. The benchmark was previously explored and does not constitute independent external validation.

## Run the demonstration from a checkout

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).

The locked inference environment targets Python 3.13 on x86-64 Linux and Windows.

Download the original **contractlens_demo.zip** from the [GitHub Releases page](https://github.com/KevinHeo9/contractlens/releases).

The archive contains the frozen model artifacts and is distributed separately from the Git repository because of its size. Do not modify or repackage the archive, as its SHA-256 hash is verified during model restoration.

From the repository root, run the following commands in order:

    uv sync --locked

    uv run --locked python scripts/restore_models.py --archive /path/to/contractlens_demo.zip

    uv run --locked python scripts/smoke_test.py

    uv run --locked streamlit run app/app.py

Replace /path/to/contractlens_demo.zip with the actual location of the downloaded archive.

Open http://localhost:8501 in your browser.

The demonstration compares Balanced Logistic Regression with LEGAL-BERT and displays saved aggregate research results. No GPU, API key, original training data, or additional training is required.

The inference environment was successfully tested in an isolated Linux CPU environment and a clean Windows GitHub checkout. Model restoration, CPU inference, Streamlit testing, and browser interaction were verified.

The lockfile supports reproducible inference; it does not guarantee bitwise-identical GPU retraining. See docs/reproducibility_check.txt for the recorded Linux environment verification.

## Data and pretrained models

- [LexGLUE / LEDGAR dataset](https://huggingface.co/datasets/coastalcph/lex_glue)
- [LEDGAR paper](https://aclanthology.org/2020.lrec-1.155/)
- [LexGLUE paper](https://aclanthology.org/2022.acl-long.297/)
- [BERT pretrained model](https://huggingface.co/google-bert/bert-base-uncased)
- [BERT paper](https://aclanthology.org/N19-1423/)
- [LEGAL-BERT pretrained model](https://huggingface.co/nlpaueb/legal-bert-base-uncased)
- [LEGAL-BERT paper](https://aclanthology.org/2020.findings-emnlp.261/)

Dataset and checkpoint revisions are recorded in the research configurations and notebooks. The ChatGPT-generated synthetic clauses and experimental conditions are documented in Notebook 05.

See MODEL_ATTRIBUTION.md for applicable dataset and pretrained model attribution.

## Coding-agent assistance

ChatGPT assisted with research planning, implementation, debugging, synthetic clause generation, interpretation, and report preparation. The notebooks were executed in Google Colab, and the application was tested locally.

## Limitations

This project uses single-label, closed-set classification. Exact-text deduplication does not establish contract-level independence or rule out pretraining overlap.

Full-data comparisons use one random seed, while synthetic augmentation experiments use three. Model probabilities are not calibrated, and long inputs may be truncated. No automatic out-of-distribution detector is implemented.

ContractLens is an academic research prototype, not a legal advisory system. Do not enter confidential information.
