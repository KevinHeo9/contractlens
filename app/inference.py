"""Local inference using the frozen ContractLens classifiers."""
import json
from pathlib import Path
import numpy as np

MODEL_PATHS = {
    'LegalBERT': 'models/transformers/legalbert/best',
    'Balanced LR': 'models/baseline/balanced_logistic_regression.joblib',
}
MAX_LENGTH = 384

def read_config(root):
    root = Path(root)
    cfg = json.loads((root / 'data/processed/dataset_config.json').read_text())
    labels = cfg['selected_categories']
    if len(labels) != 16 or cfg['label2id'] != dict(zip(labels, range(16))):
        raise ValueError('Unexpected category mapping.')
    return labels

def read_policies(root):
    return json.loads((Path(root) / 'results/final_evaluation/confidence_policy.json').read_text())

def load_classifier(root, name, device='cpu'):
    root = Path(root)
    labels = read_config(root)
    path = root / MODEL_PATHS[name]
    if name == 'Balanced LR':
        import joblib
        import sklearn
        cfg = json.loads((root / 'data/processed/dataset_config.json').read_text())
        if sklearn.__version__ != cfg['sklearn_version']:
            raise RuntimeError(f"Use scikit-learn {cfg['sklearn_version']} to reload this artifact.")
        # Only load a trusted, locally generated joblib artifact.
        model = joblib.load(path)
        if list(model.classes_) != list(range(len(labels))):
            raise ValueError('Classifier label ordering differs from configuration.')
        return model
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
    if [model.config.id2label[i] for i in range(len(labels))] != labels:
        raise ValueError('Transformer label ordering differs from configuration.')
    return tok, model

def predict_proba(name, classifier, texts, device='cpu'):
    texts = list(texts)
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError('Enter nonempty clause text.')
    if name == 'Balanced LR':
        p = classifier.predict_proba(texts)
    else:
        import torch
        tok, model = classifier
        parts = []
        with torch.inference_mode():
            for i in range(0, len(texts), 8):
                enc = tok(texts[i:i+8], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt').to(device)
                parts.append(model(**enc).logits.float().softmax(1).cpu().numpy())
        p = np.concatenate(parts)
    if p.shape != (len(texts), 16) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid classifier probabilities.')
    return p

def summarize(probabilities, labels, policy):
    p = np.asarray(probabilities)
    if p.shape != (len(labels),) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError('Invalid prediction.')
    top = np.argsort(-p, kind='stable')[:3]
    threshold = None if policy is None else policy['threshold']
    return {'top': [(labels[i], float(p[i])) for i in top], 'confidence': float(p[top[0]]),
            'threshold': threshold, 'accepted': threshold is not None and float(p[top[0]]) >= threshold}
