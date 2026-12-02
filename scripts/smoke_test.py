"""CPU inference and Streamlit regression checks on frozen models."""
import os
import sys
import json
from pathlib import Path
from artifacts import ROOT, verify_files

sys.path.insert(0, str(ROOT / "app"))
import inference
import numpy as np
import sklearn
import torch
import transformers
import streamlit
from streamlit.testing.v1 import AppTest

verify_files()
print("Python:", sys.version.split()[0])
print("torch:", torch.__version__, "transformers:", transformers.__version__,
      "sklearn:", sklearn.__version__, "streamlit:", streamlit.__version__)
labels = inference.read_config(ROOT)
reference = json.loads((ROOT / "tests/frozen_reference.json").read_text())
for name in inference.MODEL_PATHS:
    classifier = inference.load_classifier(ROOT, name, "cpu")
    actual = inference.predict_proba(name, classifier, reference["texts"], "cpu")
    expected = np.asarray(reference["probabilities"][name])
    delta = float(np.abs(actual - expected).max())
    matches = int((actual.argmax(1) == expected.argmax(1)).sum())
    print(f"{name}: {matches}/{len(expected)} labels matched; max probability delta {delta:.8f}")
    assert matches == len(expected) and delta < 0.002, f"Frozen regression mismatch: {name}"
    del classifier
os.environ["CONTRACTLENS_ROOT"] = str(ROOT)
at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=240).run()
assert not at.exception and not at.error
assert len(at.tabs) == 3
at.button(key="classify").click().run(timeout=240)
assert not at.exception and not at.error
assert sum(m.label == "Predicted category" for m in at.metric) == 2
at.radio(key="leaderboard_metric").set_value("Accuracy").run()
assert not at.exception and not at.error
assert sum(m.label == "Predicted category" for m in at.metric) == 2
print("PASS: frozen artifact, paired inference, dual-model UI and metric-switch smoke tests.")
