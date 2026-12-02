"""Pure data and presentation helpers. No model training or inference."""
from html import escape
import math
import pandas as pd

ARMS = {'real_only': 'Real data only', 'real_replay': 'Real data replay', 'synthetic': 'Synthetic augmentation'}
COLORS = {'LegalBERT': '#216655', 'Balanced LR': '#537C9E', 'BERT': '#7C91A1', 'Logistic Regression': '#7C91A1', 'BiLSTM': '#7C91A1', 'Majority Class': '#A4B3B7'}

def full_results(results):
    full = results.query("family == 'full_data' and split == 'clean'").copy()
    if full.empty or full.model.duplicated().any():
        raise ValueError('Missing or duplicate clean full-data results.')
    return full.sort_values('macro_f1', ascending=False).reset_index(drop=True)

def low_results(results):
    low = results.query("family == 'low_resource' and split == 'clean'").copy()
    low[['arm', 'seed']] = low.model.str.rsplit('_seed', n=1, expand=True)
    low['seed'] = low.seed.astype(int)
    if low.duplicated(['arm','seed']).any() or set(low.arm) != set(ARMS):
        raise ValueError('Unexpected low-resource experiment structure.')
    paired = low.pivot(index='seed', columns='arm', values='target_macro_f1').reindex(columns=list(ARMS))
    if paired.isna().any().any():
        raise ValueError('Incomplete paired seeds.')
    summary = low.groupby('arm')[['target_macro_f1','macro_f1','accuracy']].agg(['mean','std']).reindex(list(ARMS))
    summary.columns = [' '.join(c) for c in summary.columns]
    return low, paired, summary

def percent(x):
    return f'{float(x):.2%}' if pd.notna(x) else 'Unavailable'

def bars(rows, title='Score', decimals=2):
    """Zero-based percentage bars. All labels escaped; no user HTML."""
    pieces = [f'<div class="cl-bars" role="group" aria-label="{escape(title, quote=True)}">']
    for name, raw, color in rows:
        value = float(raw)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Chart scores must be finite fractions in [0, 1].')
        # Only accept fixed palette hex colors.
        if len(color) != 7 or color[0] != '#' or any(c not in '0123456789abcdefABCDEF' for c in color[1:]):
            raise ValueError('Invalid chart color.')
        safe = escape(str(name)); shown = f'{100*value:.{decimals}f}%'
        pieces.append(f'<div class="cl-bar-row"><div class="cl-bar-label">{safe}</div><div class="cl-track"><div class="cl-fill" style="width:{100*value:.8f}%;background:{color}"></div></div><div class="cl-value">{shown}</div></div>')
    pieces.append('<div class="cl-axis"><span>0%</span><span>50%</span><span>100%</span></div></div>')
    return ''.join(pieces)

def safe_table_csv(frame):
    # Protect user-entered spreadsheet formula prefixes when exported.
    frame = frame.copy()
    for col in frame.select_dtypes(include=['object','string']).columns:
        frame[col] = frame[col].map(lambda x: "'"+x if isinstance(x,str) and x.lstrip().startswith(('=','+','-','@')) else x)
    return frame.to_csv(index=False).encode('utf-8-sig')
