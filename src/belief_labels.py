'''second stage: what do people actually SAY about ai consciousness? sample, label, chart.

    python src/belief_labels.py frame     # data/belief_batches/*.csv (id, text only; blind and shuffled)
    # label every batch with docs/belief_codebook.md -> data/belief_out/<same name>.csv  (id,position,reason)
    # blind second pass on data/belief_batches/check.csv -> data/belief_check/check.csv
    python src/belief_labels.py analyse   # results/belief_stance*.csv + figure b7
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from belief_common import CATS, MIN_CELL, NAMES, strip_noise

ROOT = Path(__file__).resolve().parent.parent
DATA, RES = ROOT / 'data', ROOT / 'results'
SEED = 42
PER_CAT, AUDIT, BATCH, CHECK = 250, 50, 50, 100
POSITIONS = ['affirms', 'open', 'denies', 'joke_or_roleplay', 'no_position']
REASONS = ['own_experience', 'ai_said_so', 'behaviour_or_ability', 'emergence_theory', 'how_it_works',
           'science_or_philosophy', 'ethics_or_caution', 'other', 'none']


def excerpt(text, span, limit=900):
    t = ' '.join(strip_noise(text).split())
    at = t.find(' '.join(str(span).split())[:80])  # keep the matched passage in view
    start = max(0, at - (limit - min(len(str(span)), limit)) // 2) if at >= 0 else 0
    return t[start:start + limit]


def frame():
    d = pd.read_parquet(DATA / 'clean.parquet', columns=['id', 'category_v2', 'author', 'text'])
    flags = pd.read_parquet(DATA / 'belief_flags.parquet', columns=['id', 'cand', 'span'])
    d = d.merge(flags, on='id', validate='1:1')
    parts = []
    for c in CATS:
        x = d[d['category_v2'] == c]
        for cand, n in [(True, PER_CAT), (False, AUDIT)]:
            pool = x[x['cand'] == cand]
            if len(pool):  # simple random RECORDS (not one per author), so shares are shares of records
                parts.append(pool.sample(min(n, len(pool)), random_state=SEED).assign(pool=len(pool)))
    f = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    f.drop(columns=['text', 'span']).to_parquet(DATA / 'belief_frame.parquet', index=False)
    f['text'] = [excerpt(t, s) for t, s in zip(f['text'].fillna(''), f['span'])]
    out = DATA / 'belief_batches'
    out.mkdir(exist_ok=True)
    for old in out.glob('*.csv'):
        old.unlink()
    for i in range(0, len(f), BATCH):
        f.iloc[i:i + BATCH][['id', 'text']].to_csv(out / f'batch_{i // BATCH + 1:02d}.csv', index=False)
    f.sample(min(CHECK, len(f)), random_state=SEED + 1)[['id', 'text']].to_csv(out / 'check.csv', index=False)
    print(f.groupby(['category_v2', 'cand']).size().to_string())


def load(folder):
    files = sorted((DATA / folder).glob('*.csv'))
    if not files:
        return None
    lab = pd.concat([pd.read_csv(p, dtype=str) for p in files])
    assert lab['position'].isin(POSITIONS).all(), f'bad position in {folder}'
    assert lab['reason'].isin(REASONS).all(), f'bad reason in {folder}'
    assert not lab['id'].duplicated().any(), f'duplicate ids in {folder}'
    return lab


def analyse():
    from sklearn.metrics import cohen_kappa_score
    sys.path.insert(0, str(ROOT / 'src'))
    from helpers.style import GREY, HIGHLIGHT, INK, LIGHT, headline, new_fig, save, source_note
    f = pd.read_parquet(DATA / 'belief_frame.parquet')
    lab, chk = load('belief_out'), load('belief_check')
    assert lab is not None and set(lab['id']) == set(f['id'].astype(str)), 'label every frame id exactly once'
    d = f.assign(id=f['id'].astype(str)).merge(lab, on='id', validate='1:1')

    kappa = {}
    if chk is not None:
        j = d.merge(chk, on='id', suffixes=('', '_b'))
        kappa = {k: cohen_kappa_score(j[k], j[f'{k}_b']) for k in ['position', 'reason']}
        pd.DataFrame([{'label': k, 'kappa': v, 'n': len(j)} for k, v in kappa.items()]).to_csv(
            RES / 'belief_agreement.csv', index=False)
        print('agreement', kappa)

    rng = np.random.default_rng(SEED)
    rows = []
    for c in CATS:
        x = d[(d['category_v2'] == c) & d['cand']]
        if not len(x):
            continue
        for var, levels in [('position', POSITIONS), ('reason', REASONS)]:
            by = [g[var].to_numpy() for _, g in x.groupby('author')]
            sizes = np.array([len(v) for v in by])
            for lv in levels:
                k = np.array([(v == lv).sum() for v in by])
                idx = rng.integers(0, len(by), (2000, len(by)))
                boot = k[idx].sum(1) / sizes[idx].sum(1)
                rows.append({'category_v2': c, 'variable': var, 'level': lv, 'count': int(k.sum()), 'n': len(x),
                             'share': k.sum() / sizes.sum(), 'lo': np.percentile(boot, 2.5),
                             'hi': np.percentile(boot, 97.5)})
    s = pd.DataFrame(rows)
    s.to_csv(RES / 'belief_stance.csv', index=False)
    pd.crosstab([d['category_v2'], d['position']], d['reason']).to_csv(RES / 'belief_position_by_reason.csv')
    audit = d[~d['cand']]
    missed = audit.assign(takes_side=audit['position'].isin(['affirms', 'open', 'denies']))
    missed.groupby('category_v2')['takes_side'].agg(['sum', 'count']).to_csv(RES / 'belief_audit_misses.csv')

    p = s[s['variable'] == 'position'].pivot(index='category_v2', columns='level', values='share')
    n = s.groupby('category_v2')['n'].first()
    cats = [c for c in CATS if c in p.index and n[c] >= MIN_CELL][::-1]
    cols = {'affirms': HIGHLIGHT, 'open': LIGHT, 'denies': INK, 'joke_or_roleplay': GREY, 'no_position': '#ECEEF2'}
    fig, ax = new_fig(h=3.8)
    for i, c in enumerate(cats):
        left = 0
        for lv in POSITIONS:
            v = p.at[c, lv]
            ax.barh(i, v, left=left, color=cols[lv], height=0.6, edgecolor='white')
            if v >= 0.07:
                ax.text(left + v / 2, i, f'{v:.0%}', ha='center', va='center', fontsize=8,
                        color='white' if lv in ('affirms', 'denies') else INK)
            left += v
    ax.set_yticks(range(len(cats)), [f'{NAMES[c]}\nn={n[c]}' for c in cats])
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.grid(False)
    handles = [__import__('matplotlib').patches.Patch(color=cols[k], label=k.replace('_', ' ')) for k in POSITIONS]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.42, 1.0), ncols=5, fontsize=7,
              handlelength=1, columnspacing=0.8)
    note = 'no second pass yet'
    if kappa:
        note = f'agreement between two blind AI passes: kappa {kappa["position"]:.2f}'
        if not kappa['position'] >= 0.70:
            note += ' - BELOW 0.70, do not use'
    top = headline(fig, 'What people say when the topic is an AI\'s inner life',
                   'Random sample of records that raise the topic; the author\'s own position.', wrap=62)
    fig.subplots_adjust(top=top - 0.09, bottom=0.1, left=0.19, right=0.97)
    source_note(fig, f'AI-labelled, not human-validated; {note}.')
    print(save(fig, 'fig_b7_stance'))


if __name__ == '__main__':
    {'frame': frame, 'analyse': analyse}[sys.argv[1]]()
