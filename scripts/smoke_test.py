"""Verify model hashes, CPU inference and a real Streamlit interaction."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest
from restore_models import digest

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--references', type=Path, help='Optional local validation reference JSON')
args = parser.parse_args()
manifest = json.loads((ROOT/'artifacts_manifest.json').read_text(encoding='utf-8'))
for rel, expected in {**manifest['model_files'], **manifest['source_files']}.items():
    assert digest(ROOT/rel) == expected, f'Artifact changed: {rel}'
spec = importlib.util.spec_from_file_location('contractlens_demo', ROOT/'app'/'app.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
example = 'The receiving party shall not disclose confidential information without prior written consent.'
labels, probs = app.predict([example], ROOT)
assert len(labels) == 16
assert all(labels[int(p.argmax(1)[0])] == 'Confidentiality' for p in probs.values())
if args.references:
    ref = json.loads(args.references.read_text(encoding='utf-8'))
    labels, probs = app.predict(ref['texts'], ROOT)
    assert labels == ref['categories']
    for name, p in probs.items():
        expected = np.asarray(ref['probabilities'][name])
        np.testing.assert_array_equal(p.argmax(1), expected.argmax(1))
        np.testing.assert_allclose(p, expected, rtol=2e-4, atol=2e-5)
        print(f'{name}: {len(p)}/{len(p)} reference labels; max probability difference {np.max(np.abs(p-expected)):.9g}')
at = AppTest.from_file(str(ROOT/'app'/'app.py'), default_timeout=180).run()
assert not at.exception, str(at.exception)
at.button[0].click().run(timeout=180)
assert not at.exception, str(at.exception)
assert [m.value for m in at.metric if m.label == 'Predicted category'] == ['Confidentiality']*2
print('Locked CPU inference and Streamlit smoke test: PASS')
