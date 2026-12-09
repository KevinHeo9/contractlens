# ContractLens — demonstration

This small inference-only Streamlit app compares the validation-selected Balanced LR model with the validation-selected LegalBERT checkpoint. Both were trained in the current academic project. The Research results tab displays the saved aggregate outputs from Notebook 06; it does not recompute or invent scores.

## Local use

Extract the demo ZIP into a new directory. Open a terminal in that directory. Python 3.13 is the environment used in the current research; use a fresh virtual environment with the tested version listed in `app/demo_checks.json` and the requirements in `app/requirements.txt`. Install the CPU PyTorch wheel from the official PyTorch CPU index before installing the other requirements. From the extracted root, run `python -m streamlit run app/app.py`. A GPU or LLM API key is not needed. The next repository phase will establish and test a locked uv environment; this ZIP is not a clean-clone verification.

Only load the trusted project-generated joblib file; joblib deserialization can execute code. Do not submit confidential clauses. This is a closed-set academic classifier, not legal advice or production legal review. Raw scores are not calibrated probabilities of correctness. LegalBERT may truncate long clauses.

Sources: LEDGAR from LexGLUE (https://huggingface.co/datasets/coastalcph/lex_glue), LegalBERT (https://huggingface.co/nlpaueb/legal-bert-base-uncased), fine-tuned on the selected categories. Review upstream license and attribution obligations before distributing model weights publicly.
