"""ContractLens V2: frozen-model inference and evidence dashboard."""
import json
import os
from pathlib import Path
from html import escape
import pandas as pd
import streamlit as st
import torch
from inference import MODEL_PATHS, MAX_LENGTH, read_config, read_policies, load_classifier, predict_proba, summarize
from dashboard import ARMS, COLORS, full_results, low_results, percent, bars, safe_table_csv

st.set_page_config(page_title='ContractLens | Contract Intelligence', page_icon='📄', layout='wide')
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('CONTRACTLENS_ROOT', str(HERE.parent))).expanduser().resolve()
OUT = ROOT / 'results/final_evaluation'
DEVICE = 'cuda' if torch.cuda.is_available() and os.environ.get('CONTRACTLENS_CPU') != '1' else 'cpu'

@st.cache_resource(show_spinner='Loading frozen classifier…')
def get_model(root, name, device):
    return load_classifier(root, name, device)

@st.cache_data
def read_csv(path):
    return pd.read_csv(path)

CSS = '''<style>
.block-container {max-width: 1250px; padding-top: 2rem; padding-bottom: 3rem;}
.cl-hero {background: #153c36; color:#ffffff; padding: 24px 28px; border-radius: 14px; margin-bottom: 16px;}
.cl-hero h1 {color: #ffffff !important; margin:0; padding:0; font-size:2.25rem; letter-spacing:-0.035em;}
.cl-hero p {color:#d6e8e2 !important; margin:8px 0 0; font-size:0.95rem;}
.cl-eyebrow {color:#b8d7cb; font-size:0.76rem; letter-spacing:0.12em; font-weight:700; text-transform:uppercase; margin-bottom:6px;}
.cl-bars {margin:12px 0 20px; font-size:0.9rem;}
.cl-bar-row {display:grid; grid-template-columns:minmax(95px, 32%) minmax(45px,1fr) 72px; gap:12px; align-items:center; margin:11px 0;}
.cl-bar-label {font-weight:550; overflow-wrap:anywhere;}
.cl-track {height:16px; border-radius:5px; background:#e5ecea; overflow:hidden;}
.cl-fill {height:100%; border-radius:4px;}
.cl-value {font-variant-numeric:tabular-nums; font-weight:600; text-align:right;}
.cl-axis {margin-left:calc(32% + 12px); margin-right:84px; display:flex; justify-content:space-between; font-size:0.72rem; opacity:0.8;}
.cl-overview {border-left:4px solid #216655; background:#eaf4ef; color:#153c36; padding:13px 16px; border-radius:6px; margin:10px 0 18px;}
.cl-overview strong {color:#153c36;}
.cl-muted {font-size:0.85rem; opacity:0.85;}
@media(max-width:650px){.cl-bar-row{grid-template-columns:1fr 68px;gap:4px 8px}.cl-bar-label{grid-column:1/-1}.cl-axis{margin-left:0;margin-right:76px}.cl-hero{padding:18px}}
</style>'''
st.markdown(CSS, unsafe_allow_html=True)
try:
    labels = read_config(ROOT)
    policies = read_policies(ROOT)
    results = read_csv(OUT/'test_results.csv')
    confidence = read_csv(OUT/'confidence_test_policy.csv')
    audit = json.loads((OUT/'test_audit.json').read_text())
    paired = json.loads((OUT/'paired_full_data.json').read_text())
    full = full_results(results)
    low, seed_pairs, agg = low_results(results)
    legal = full.set_index('model').loc['LegalBERT']
    total = int(audit['primary_clean'])
except (OSError, ValueError, KeyError) as exc:
    st.error(f'Missing or invalid experiment artifacts: {exc}')
    st.info('Set CONTRACTLENS_ROOT to the folder containing data/, models/, and results/. See README.md.')
    st.stop()

st.markdown('''<div class="cl-hero"><div class="cl-eyebrow">Applied deep learning · Research demonstration</div><h1>ContractLens</h1><p>AI-powered contract intelligence &nbsp; | &nbsp; Frozen models · Reproducible evidence</p></div>''',unsafe_allow_html=True)
a,b,c,d = st.columns(4)
a.metric('LegalBERT test accuracy', percent(legal.accuracy))
b.metric('LegalBERT test Macro F1', percent(legal.macro_f1))
c.metric('Clean held-out clauses', f'{total:,}')
d.metric('Supported categories', len(labels))
st.caption('Held-out results for the selected LEDGAR task, not a guarantee for new inputs. Research prototype · not legal advice · do not enter confidential text.')
with st.expander('Research scope & responsible use', expanded=False):
    st.warning('Research demonstration only, not legal advice or a validated legal-review system. The classifier assumes one of 16 selected categories. Out-of-scope or multi-topic clauses may receive misleadingly high probabilities. Do not enter confidential text.')

classify, evidence, reliability = st.tabs(['Clause classifier', 'Research results', 'Reliability & limitations'])
EXAMPLES = {
    'Confidentiality': 'The receiving party shall not disclose confidential information to any third party without prior written consent.',
    'Termination': "Either party may terminate this Agreement by providing thirty days' prior written notice.",
    'Payment': 'The customer shall pay all outstanding invoices within sixty days of receipt.',
    'Intellectual property': 'All intellectual property developed under this Agreement shall remain the exclusive property of the company.',
    'Arbitration': 'Any dispute arising from this Agreement shall be resolved through binding arbitration.',
    'Multi-topic (stress test)': 'Upon termination of this Agreement, the customer shall pay all outstanding fees and return or destroy any confidential information received from the supplier.',
    'Out-of-scope (stress test)': 'The cafeteria serves breakfast between seven and nine every weekday.',
    'Custom clause': '',
}
with classify:
    st.header('01 / Clause classifier')
    st.caption('Compare the two frozen classifiers on a single provision. Demonstration examples are illustrative, not test cases.')
    st.info('Single-label research classifier. No out-of-scope detector is trained; multi-topic clauses and unsupported inputs require human review. Do not enter confidential information.')
    left,right = st.columns([2,1])
    with left:
        example = st.selectbox('Demonstration example', list(EXAMPLES), key='example')
    if st.session_state.get('previous_example') != example:
        st.session_state['clause_input'] = EXAMPLES[example]
        st.session_state['previous_example'] = example
    with right:
        choice = st.radio('Model', ['Compare both','LegalBERT','Balanced LR'], key='model_choice', horizontal=True)
    text = st.text_area('Clause text', key='clause_input', height=150, max_chars=20000)
    st.caption(f'{len(text.split()):,} words · Inference device: {DEVICE.upper()} · LegalBERT maximum {MAX_LENGTH} tokens including special tokens.')
    demo_stress = example in ('Multi-topic (stress test)','Out-of-scope (stress test)') and text == EXAMPLES[example]
    if demo_stress:
        st.warning('This is a known stress-test example, not a single-label evaluation item. Review is recommended regardless of model probability.')
    signature = (text, choice, example)
    if st.session_state.get('prediction_signature') != signature:
        st.session_state.pop('prediction_payload', None)
    if st.button('Classify clause', key='classify', type='primary'):
        st.session_state.pop('prediction_payload', None)
        if not text.strip():
            st.info('Enter a clause to classify.')
        else:
            names = list(MODEL_PATHS) if choice == 'Compare both' else [choice]
            predictions, errors = {}, {}
            with st.spinner('Running frozen model inference…'):
                for name in names:
                    try:
                        device = DEVICE if name == 'LegalBERT' else 'cpu'
                        model = get_model(str(ROOT), name, device)
                        p = predict_proba(name, model, [text], device)[0]
                        info = summarize(p, labels, policies[name])
                        info['token_length'] = None
                        if name == 'LegalBERT':
                            tok, _ = model
                            info['token_length'] = len(tok(text, truncation=False, verbose=False)['input_ids'])
                        predictions[name] = info
                    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
                        errors[name] = str(exc)
            st.session_state['prediction_signature'] = signature
            st.session_state['prediction_payload'] = (predictions, errors)
    payload = st.session_state.get('prediction_payload')
    if payload:
        predictions, errors = payload
        st.subheader('Prediction comparison')
        for name, message in errors.items():
            st.error(f'{name} inference failed: {message}')
        if predictions:
            cols = st.columns(len(predictions))
            truncated = False
            for (name, info), col in zip(predictions.items(), cols):
                with col:
                    st.markdown(f'### {name}')
                    st.metric('Predicted category', info['top'][0][0])
                    st.metric('Maximum model probability', percent(info['confidence']))
                    st.caption('Frozen threshold: '+(f"{info['threshold']:.0%}" if info['threshold'] is not None else 'Unavailable'))
                    if info['accepted']:
                        st.success('Meets confidence threshold — not legal approval')
                    else:
                        st.warning('Below threshold — prioritize human review')
                    st.markdown('**Top three categories**')
                    st.markdown(bars([(label,value,COLORS[name]) for label,value in info['top']],title=f'{name} top three model probabilities'),unsafe_allow_html=True)
                    if info['token_length'] is not None and info['token_length'] > MAX_LENGTH:
                        truncated = True
                        st.warning(f"Input has {info['token_length']} tokens; LegalBERT truncates after {MAX_LENGTH} tokens.")
            disagrees = len(predictions)==2 and len({x['top'][0][0] for x in predictions.values()})>1
            if disagrees:
                st.warning('Models disagree — prioritize human review regardless of confidence.')
            elif len(predictions)==2:
                st.caption('Both models predict the same category. Agreement is not proof of correctness.')
            if demo_stress or truncated or disagrees or errors or any(not x['accepted'] for x in predictions.values()):
                st.warning('Review recommendation: prioritize human review.')
            else:
                st.info('Review recommendation: no additional flag from these limited checks. Human oversight remains necessary.')
            st.caption('Raw model probabilities are not guaranteed probabilities of correctness. The frozen thresholds were evaluated individually; combined disagreement and truncation flags are conservative UI heuristics, not a separately validated policy.')
            export = pd.DataFrame([{'Model':name,'Rank':rank,'Category':label,'Probability':value,'Frozen threshold':info['threshold'],'Meets threshold':info['accepted']} for name,info in predictions.items() for rank,(label,value) in enumerate(info['top'],1)])
            st.download_button('Download prediction summary (CSV)',safe_table_csv(export),'contractlens_predictions.csv','text/csv',key='download_predictions')
    else:
        st.caption('Select Classify clause to run the actual trained models. No illustrative probabilities are substituted.')
    with st.expander('Supported categories (16)'):
        st.write(', '.join(labels))

with evidence:
    st.header('02 / Research results')
    st.caption(f'Primary population: {total:,} exact-text-cleaned clauses across 16 categories. No training or threshold tuning on test data.')
    metric = st.radio('Leaderboard metric', ['Macro F1','Accuracy','Weighted F1'], horizontal=True, key='leaderboard_metric')
    column = {'Macro F1':'macro_f1','Accuracy':'accuracy','Weighted F1':'weighted_f1'}[metric]
    ordered = full.sort_values(column,ascending=False)
    st.markdown(bars([(r.model,getattr(r,column),COLORS.get(r.model,'#7C91A1')) for r in ordered.itertuples()],title=f'Clean test {metric}'),unsafe_allow_html=True)
    table = full[['model','accuracy','macro_f1','weighted_f1']].rename(columns={'model':'Model','accuracy':'Accuracy','macro_f1':'Macro F1','weighted_f1':'Weighted F1'})
    st.dataframe(table.style.format({x:'{:.2%}' for x in ['Accuracy','Macro F1','Weighted F1']}),hide_index=True,use_container_width=True,height=252)
    lo,hi = paired['bootstrap_95_percentile_interval']
    a,b = st.columns(2)
    a.metric('LegalBERT vs. Balanced LR — Macro F1',f"{100*paired['macro_f1_difference']:+.2f} pp")
    b.metric('Paired bootstrap 95% interval',f'{100*lo:+.2f} to {100*hi:+.2f} pp')
    st.caption('Exploratory paired row-bootstrap; does not capture contract clustering or repeated training runs.')
    st.markdown('<div class="cl-overview"><strong>Finding 1 — Model complexity is not sufficient.</strong> A strong traditional baseline remains competitive. LegalBERT leads on the primary held-out metric.</div>',unsafe_allow_html=True)
    st.divider()
    st.subheader('Where models succeed and struggle')
    class_model = st.selectbox('Class report model',full.model.tolist(),key='class_report_model')
    report = read_csv(OUT/f"{class_model.replace(' ','_')}_test_class_report.csv").set_index('Unnamed: 0').reindex(labels)
    report.index.name = 'Category'
    sorted_report = report.sort_values('f1-score',ascending=False)
    st.markdown(bars([(name,row['f1-score'],'#B46C31' if name=='Indemnity' else '#216655') for name,row in sorted_report.iterrows()],title=f'{class_model} per-class test F1'),unsafe_allow_html=True)
    indemn = report.loc['Indemnity']
    st.caption(f"Indemnity: F1 {percent(indemn['f1-score'])}, recall {percent(indemn['recall'])}, support {int(indemn['support'])}. Related labels may be difficult to distinguish; small class counts limit certainty.")
    st.dataframe(report.reset_index().rename(columns={'precision':'Precision','recall':'Recall','f1-score':'F1','support':'Support'}).style.format({'Precision':'{:.2%}','Recall':'{:.2%}','F1':'{:.2%}','Support':'{:.0f}'}),hide_index=True,use_container_width=True,height=610)
    st.divider()
    st.subheader('Does synthetic data help?')
    st.caption('Controlled low-resource experiment · Target Macro F1 · Independent clean test · Three training seeds per arm')
    avg = agg['target_macro_f1 mean']
    st.markdown(bars([(ARMS[k],avg[k],{'real_only':'#537C9E','real_replay':'#216655','synthetic':'#B46C31'}[k]) for k in ARMS],title='Mean target Macro F1 on test'),unsafe_allow_html=True)
    validation_path=OUT/'v2_augmentation_validation_summary.csv'
    if validation_path.exists():
        validation=read_csv(validation_path).set_index('arm').reindex(list(ARMS))
        comparison=pd.DataFrame({'Training arm':[ARMS[k] for k in ARMS],'Validation target F1':validation['target_macro_f1_mean'].to_numpy(),'Test target F1':avg.to_numpy()})
        st.markdown('**Validation versus held-out test (target Macro F1)**')
        st.markdown(bars([(f'{ARMS[k]} / validation',validation.loc[k,'target_macro_f1_mean'],'#8DA8B9') for k in ARMS],title='Mean validation target Macro F1'),unsafe_allow_html=True)
        st.dataframe(comparison.style.format({'Validation target F1':'{:.2%}','Test target F1':'{:.2%}'}),hide_index=True,use_container_width=True)
    delta = seed_pairs['synthetic']-seed_pairs['real_replay']
    a,b = st.columns(2)
    a.metric('Synthetic − replay (mean target F1)',f'{100*delta.mean():+.2f} pp')
    b.metric('Seeds where synthetic underperformed',f'{int((delta<0).sum())} / {len(delta)}')
    seed_table=seed_pairs.rename(columns=ARMS).copy(); seed_table['Synthetic − replay (pp)']=100*delta; seed_table.index.name='Seed'
    st.dataframe(seed_table.reset_index().style.format({**{x:'{:.2%}' for x in ARMS.values()},'Synthetic − replay (pp)':'{:+.2f}'}),hide_index=True,use_container_width=True)
    detail=agg.rename(index=ARMS,columns={'target_macro_f1 mean':'Target F1 mean','target_macro_f1 std':'Target F1 SD','macro_f1 mean':'Overall F1 mean','macro_f1 std':'Overall F1 SD','accuracy mean':'Accuracy mean','accuracy std':'Accuracy SD'}); detail.index.name='Training arm'
    st.dataframe(detail.reset_index().style.format({col:('{:.2%}' if not col.endswith('SD') else lambda x:f'{100*x:.2f} pp') for col in detail.columns}),hide_index=True,use_container_width=True)
    st.caption('SD is sample standard deviation across seeds (percentage points). The same synthetic corpus was reused. Replay and synthetic use matched training counts.')
    length_path=OUT/'v2_synthetic_length_summary.json'
    if length_path.exists():
        length=json.loads(length_path.read_text()); a,b=st.columns(2)
        a.metric('Real target median words',f"{length['real_target_median_words']:g}")
        b.metric('Synthetic median words',f"{length['synthetic_median_words']:g}")
    st.markdown('<div class="cl-overview"><strong>Finding 2 — Synthetic data is not automatically better.</strong> In this experiment, synthetic data did not outperform replay on mean target F1. Shorter, more formulaic synthetic clauses may contribute to distribution mismatch; causation was not established.</div>',unsafe_allow_html=True)

with reliability:
    st.header('03 / Reliability & limitations')
    st.caption('Validation-selected policy: maximize coverage subject to at least 98% observed accuracy and 100 accepted examples. Thresholds frozen before final test.')
    for name in ('LegalBERT','Balanced LR'):
        r=confidence.set_index('model').loc[name]
        st.subheader(name)
        a,b,c=st.columns(3)
        a.metric('Frozen threshold',f"{r['threshold']:.0%}" if pd.notna(r['threshold']) else 'Unavailable')
        b.metric('Test coverage',percent(r['coverage']))
        c.metric('Accepted test accuracy',percent(r['accepted_accuracy']))
        if pd.notna(r['accepted']):
            accepted=int(r['accepted']); referred=total-accepted
            st.progress(float(r['coverage']))
            st.caption(f'{accepted:,} meet threshold · {referred:,} referred for review · {total:,} total')
            if pd.notna(r['accepted_accuracy']):
                incorrect=round(accepted*(1-float(r['accepted_accuracy'])))
                st.caption(f'{incorrect:,} incorrect predictions still met threshold (derived from saved counts and accuracy).')
        a,b=st.columns(2)
        a.metric('Ten-bin ECE',percent(r['ece_10_bins']))
        b.metric('High-confidence errors (≥90%)',int(r['high_confidence_errors']))
    st.markdown('<div class="cl-overview"><strong>Finding 3 — Confidence is not correctness.</strong> A low aggregate calibration error and a high accepted accuracy do not eliminate confident mistakes.</div>',unsafe_allow_html=True)
    st.divider()
    st.subheader('Calibration on the clean test set')
    if (OUT/'test_reliability.png').exists():
        st.image(str(OUT/'test_reliability.png'),caption='Frozen reliability diagram · 10 bins')
    bins_path=OUT/'reliability_bins.csv'
    if bins_path.exists():
        bins=read_csv(bins_path).copy()
        bins['Confidence bin']=bins.bin.map(lambda j:f'{10*int(j)}–{10*(int(j)+1)}%')
        bins=bins.rename(columns={'model':'Model','count':'Count','mean_confidence':'Mean probability','accuracy':'Observed accuracy'})
        st.dataframe(bins[['Model','Confidence bin','Count','Mean probability','Observed accuracy']].style.format({'Mean probability':'{:.2%}','Observed accuracy':'{:.2%}'}),hide_index=True,use_container_width=True,height=min(740,36*(len(bins)+1)+5))
        st.caption('Only nonempty bins are shown. Low-count bins can have unstable observed accuracy.')
    else:
        st.caption('Bin counts are not included in the original demo bundle. The V2 Colab export includes the measured reliability_bins.csv; no counts are estimated here.')
    st.markdown('ECE is a sample-weighted average of the absolute difference between mean maximum probability and empirical accuracy in each bin. It does not guarantee reliable individual predictions.')
    st.subheader('Research limitations')
    st.markdown('''- **Data independence:** exact-text deduplication does not establish contract-level or near-duplicate independence.\n- **Scope:** 16 selected single-label categories, not an unrestricted contract-review system. Indemnity and Indemnifications can be ambiguous.\n- **Training variability:** full-data models use one training seed; low-resource experiments reuse one synthetic corpus across three seeds.\n- **Synthetic quality:** clauses were substantially shorter than real target clauses; detailed human quality review was not documented before training.\n- **Inference:** LegalBERT truncates inputs beyond 384 tokens including special tokens. Raw probabilities and thresholds may not transfer to new domains.\n- **Policy:** aggregate held-out performance is descriptive, not a guarantee of legal correctness or a validation of the additional UI heuristics.''')
    st.warning('Research demonstration only. Not legal advice or a validated legal-review system. Never enter confidential text.')
st.divider()
st.caption('ContractLens V2 · Local inference with frozen artifacts · LEDGAR / LexGLUE · Research prototype')
