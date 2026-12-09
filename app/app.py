
"""ContractLens: inference-only academic demonstration of two frozen models."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sklearn

ROOT = Path(__file__).resolve().parent.parent

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def load_models(root):
    root = Path(root)
    cfg = read_json(root / "project_config.json")
    base = root / "models" / "baseline"
    bc = read_json(base / "baseline_config.json")
    trans = root / "models" / "transformers"
    tc = read_json(trans / "transformer_config.json")
    folder = (trans / tc["model_manifests"]["LegalBERT"]).parent
    mc = read_json(folder / "model_config.json")
    categories = cfg["categories"]
    if not (categories == bc["categories"] == mc["categories"] == tc["categories"]):
        raise ValueError("Inconsistent label mapping")
    if sklearn.__version__ != bc["package_versions"]["scikit-learn"]:
        raise RuntimeError("Install the recorded scikit-learn version before loading the trusted local model.")
    # Load only the model produced by this project, never an untrusted upload.
    lr = joblib.load(base / bc["model_files"]["Balanced LR"])
    if set(map(int, lr.classes_)) != set(range(len(categories))):
        raise ValueError("Unexpected baseline labels")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).float().cpu().eval()
    if model.config.id2label != dict(enumerate(categories)):
        raise ValueError("Unexpected Transformer labels")
    return categories, lr, tokenizer, model, int(mc["settings"]["max_length"])

@torch.inference_mode()
def predict(texts, root=ROOT):
    categories, lr, tokenizer, model, cap = load_models(str(root))
    raw = lr.predict_proba(texts)
    linear = np.zeros((len(texts), len(categories)), dtype=raw.dtype)
    linear[:, np.asarray(lr.classes_, dtype=int)] = raw
    chunks = []
    for start in range(0, len(texts), 8):
        batch = tokenizer(texts[start:start+8], truncation=True, max_length=cap,
                          padding=True, pad_to_multiple_of=8, return_tensors="pt")
        chunks.append(model(**batch).logits.float().softmax(1).numpy())
    legal = np.concatenate(chunks)
    for p in (linear, legal):
        if p.shape != (len(texts), len(categories)) or not np.isfinite(p).all():
            raise ValueError("Invalid model output")
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    return categories, {"Balanced LR": linear, "LegalBERT": legal}

def main():
    st.set_page_config(page_title="ContractLens", layout="wide")
    st.title("ContractLens")
    st.caption("Applied Deep Learning | Commercial contract clause classification")
    st.info("Academic prototype. One label per clause, 16 supported categories. Not legal advice. Do not enter confidential information.")
    demo, research = st.tabs(["Clause classification", "Research results"])
    with demo:
        examples = {"Confidentiality": "The receiving party shall not disclose confidential information without prior written consent.",
                    "Payments": "The customer shall pay all undisputed invoices within thirty days of receipt.",
                    "Mixed topics": "Upon termination, the customer shall pay outstanding fees and return all confidential information.",
                    "Outside scope": "The cafeteria serves breakfast between seven and nine every weekday."}
        selected = st.selectbox("Example clause", list(examples), key="example")
        text = st.text_area("Clause text", value=examples[selected], height=130, key=f"clause_{selected}")
        st.caption("The linear model uses TF-IDF features. LegalBERT uses a limited-length token sequence. Scores are raw model probabilities, not calibrated confidence or legal conclusions.")
        if st.button("Classify clause", key="classify", type="primary"):
            if not text.strip():
                st.warning("Enter a non-empty clause.")
            elif len(text) > 30000:
                st.warning("Please enter one shorter clause (maximum 30,000 characters).")
            else:
                with st.spinner("Running both saved models on CPU…"):
                    categories, probs = predict([text])
                    _, _, tokenizer, _, cap = load_models(str(ROOT))
                    token_count = len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
                st.caption(f"LegalBERT input: {token_count} tokens including special tokens; limit {cap}.")
                if token_count > cap:
                    st.warning("LegalBERT truncated the input. Some information was not processed.")
                cols = st.columns(2)
                for col, (name, p) in zip(cols, probs.items()):
                    best = np.argsort(p[0])[::-1][:3]
                    with col:
                        st.subheader(name)
                        st.metric("Predicted category", categories[int(best[0])])
                        st.dataframe(pd.DataFrame({"Category": [categories[i] for i in best],
                                      "Model probability (%)": (100*p[0,best]).round(2)}), hide_index=True)
                if probs["Balanced LR"].argmax(1)[0] != probs["LegalBERT"].argmax(1)[0]:
                    st.warning("The models disagree. Review the clause manually.")
                st.caption("Agreement does not guarantee correctness. Mixed-topic or out-of-scope inputs can receive confident but inappropriate labels; no automatic out-of-distribution detector is implemented.")
        with st.expander("Supported categories"):
            st.write(", ".join(read_json(ROOT / "project_config.json")["categories"]))
    with research:
        tables = ROOT / "results" / "tables"
        figures = ROOT / "results" / "figures"
        ev = read_json(ROOT / "results" / "evaluation" / "evaluation_config.json")
        st.subheader("Frozen-model benchmark results")
        st.caption(f"Common cleaned official test split: {ev['test_rows']:,} clauses. The benchmark was used in earlier exploratory work; not external validation.")
        full = pd.read_csv(tables / "06_full_model_metrics.csv")
        cols = ["model", "accuracy", "macro_f1", "weighted_f1", "validation_macro_f1"]
        shown = full[cols].copy()
        for c in cols[1:]: shown[c] = (shown[c]*100).round(2)
        shown.columns = ["Model", "Test accuracy (%)", "Test macro F1 (%)", "Test weighted F1 (%)", "Validation macro F1 (%)"]
        st.dataframe(shown, hide_index=True)
        st.image(str(figures / "06_full_model_comparison.png"))
        st.subheader("Low-resource synthetic augmentation")
        aug = pd.read_csv(tables / "06_augmentation_validation_test.csv")
        for c in ["validation_target_macro_f1", "test_target_macro_f1"]: aug[c] = (aug[c]*100).round(2)
        st.dataframe(aug.rename(columns={"arm":"Condition", "validation_target_macro_f1":"Validation target F1 (%)", "test_target_macro_f1":"Test target F1 (%)"}), hide_index=True)
        st.image(str(figures / "06_augmentation_comparison.png"))
        st.subheader("Class-level error patterns")
        st.image(str(figures / "06_class_f1.png"))
        st.caption("Three augmentation seeds; single-seed full-data comparisons. Exact-text cleaning does not establish contract-level independence. No training or threshold tuning occurs in this app.")

if __name__ == "__main__":
    main()
