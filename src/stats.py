'''statistics for stage 2.

usage:
    python src/stats.py validate    # self-check agreement + dictionary comparison -> results/validation.csv, results/disagreements.csv
    python src/stats.py prevalence  # shares by category with author-cluster bootstrap ci -> results/prevalence.csv, results/qvalues.csv

validation here is NOT a human check: pass A = main labels (claude in session + subagents),
pass B = blind re-label of 80 texts by a fresh subagent. we report agreement, not accuracy.
'''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers.lexicons import LABEL_TO_LEXICON, lexicon_flag  # noqa: E402
from merge_labels import LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
SEED = 42
N_BOOT = 2000
MIN_POS = 10
KAPPA_MIN = 0.70


def safe_kappa(a, b):
    '''nan when both raters use one value only (kappa is not defined there).'''
    if a.nunique() == 1 and b.nunique() == 1:
        return np.nan
    return cohen_kappa_score(a, b)


def boot_ci(a, b, fn, rng):
    n = len(a)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        v = fn(a.iloc[i].reset_index(drop=True), b.iloc[i].reset_index(drop=True))
        if not np.isnan(v):
            vals.append(v)
    if len(vals) < N_BOOT * 0.5:
        return np.nan, np.nan
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def validate():
    rng = np.random.default_rng(SEED)
    labels = pd.read_parquet(ROOT / 'data' / 'labels.parquet')
    rows = []
    for p in sorted((ROOT / 'data' / 'selfcheck_out').glob('selfcheck_*.json')):
        rows += json.loads(p.read_text(encoding='utf-8'))
    b = pd.DataFrame(rows).set_index('id')
    a = labels.set_index('id').loc[b.index]
    assert len(b) == 80

    out = []
    # 1) self-agreement on 80 texts
    for k in LABELS + ['any_label']:
        if k == 'any_label':
            xa, xb = (a[LABELS].sum(axis=1) > 0).astype(int), (b[LABELS].sum(axis=1) > 0).astype(int)
        else:
            xa, xb = a[k].astype(int), b[k].astype(int)
        xa, xb = xa.reset_index(drop=True), xb.reset_index(drop=True)
        kap = safe_kappa(xa, xb)
        lo, hi = boot_ci(xa, xb, safe_kappa, rng)
        out.append({'comparison': 'self_check_A_vs_B', 'label': k, 'n': len(xa), 'pos_A': int(xa.sum()),
                    'pos_B': int(xb.sum()), 'agreement': (xa == xb).mean(), 'kappa': kap, 'kappa_lo': lo,
                    'kappa_hi': hi, 'f1': f1_score(xa, xb, zero_division=np.nan)})
    st = (a['stance'] == b['stance']).mean()
    out.append({'comparison': 'self_check_A_vs_B', 'label': 'stance', 'n': 80, 'agreement': st,
                'kappa': cohen_kappa_score(a['stance'], b['stance'])})

    # 2) dictionary (hw3 lexicon, any match) vs claude labels on the whole labelled frame
    for k, lex in LABEL_TO_LEXICON.items():
        y = labels[k].astype(int)
        d = lexicon_flag(labels['text_cut'], k)
        out.append({'comparison': f'lexicon_{lex}_vs_claude', 'label': k, 'n': len(y), 'pos_A': int(y.sum()),
                    'pos_B': int(d.sum()), 'agreement': (y == d).mean(), 'kappa': safe_kappa(y, d),
                    'f1': f1_score(y, d, zero_division=np.nan),
                    'precision': precision_score(y, d, zero_division=np.nan),
                    'recall': recall_score(y, d, zero_division=np.nan)})
    res = pd.DataFrame(out)
    pos_frame = labels[LABELS].sum()
    res['pos_in_frame'] = res['label'].map(pos_frame)
    sc = res['comparison'] == 'self_check_A_vs_B'
    res['usable'] = ''
    m = sc & res['label'].isin(LABELS)
    res.loc[m, 'usable'] = np.select(
        [res.loc[m, 'pos_in_frame'] < MIN_POS, res.loc[m, 'kappa'].isna(), res.loc[m, 'kappa'] >= KAPPA_MIN],
        ['too rare', 'not checked (no positives in self-check)', 'yes'], 'low agreement')
    res.round(3).to_csv(RES / 'validation.csv', index=False)

    # disagreements: ids and labels only (no texts in results/)
    dis = []
    for k in LABELS:
        for i in a.index[a[k] != b.loc[a.index, k]]:
            dis.append({'id': i, 'label': k, 'A': int(a.at[i, k]), 'B': int(b.at[i, k]),
                        'stance_A': a.at[i, 'stance'], 'stance_B': b.at[i, 'stance'],
                        'category_v2': a.at[i, 'category_v2']})
    pd.DataFrame(dis).to_csv(RES / 'disagreements.csv', index=False)
    pd.set_option('display.width', 200)
    print(res.round(2).to_string(index=False))
    print('disagreements', len(dis))


CATS = ['general_ai', 'ai_partners', 'ai_sentience', 'mental_health']


def cluster_boot_share(df, col, rng, n_boot=N_BOOT):
    '''share of col==1 with 95% ci from a bootstrap over authors (resample authors, keep all their rows).'''
    g = df.groupby('author')[col].agg(['sum', 'count'])
    s, c = g['sum'].to_numpy(), g['count'].to_numpy()
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    boots = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return s.sum() / c.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), boots


def prevalence():
    from scipy.stats import fisher_exact
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(ROOT / 'data' / 'labels.parquet')
    df['len_tercile'] = pd.qcut(df['n_words'], 3, labels=['short', 'medium', 'long']).astype(str)
    for k in LABELS:
        df[f'{k}_sincere'] = ((df[k] == 1) & (df['stance'] == 'sincere')).astype(int)
    baselines = {'baseline_all': df['category_v2'] == 'general_ai',
                 'baseline_nosing': (df['category_v2'] == 'general_ai') & (df['subreddit'] != 'singularity')}
    rows, tests = [], []
    for variant in ['all', 'sincere']:
        for k in LABELS:
            col = k if variant == 'all' else f'{k}_sincere'
            npos = int(df[col].sum())
            for stratum, sub in [('all', df)] + [(f'type={t}', df[df['type'] == t]) for t in ['submission', 'comment']] \
                    + [(f'length={t}', df[df['len_tercile'] == t]) for t in ['short', 'medium', 'long']]:
                if stratum != 'all' and variant == 'sincere':
                    continue
                base_res = {}
                for bname, bmask in baselines.items():
                    bsub = sub[bmask.loc[sub.index]]
                    base_res[bname] = cluster_boot_share(bsub, col, rng) if len(bsub) else None
                for cat in CATS:
                    csub = sub[sub['category_v2'] == cat]
                    if not len(csub):
                        continue
                    p, lo, hi, boots = cluster_boot_share(csub, col, rng)
                    r = {'variant': variant, 'label': k, 'stratum': stratum, 'category_v2': cat, 'n': len(csub),
                         'positives': int(csub[col].sum()), 'share': p, 'ci_lo': lo, 'ci_hi': hi,
                         'label_positives_total': npos, 'too_rare': npos < MIN_POS}
                    for bname, br in base_res.items():
                        if br is None or cat == 'general_ai':
                            continue
                        bp, _, _, bboots = br
                        bsub = sub[baselines[bname].loc[sub.index]]
                        diff = boots - bboots
                        r[f'diff_pp_{bname}'] = (p - bp) * 100
                        r[f'diff_lo_{bname}'] = np.percentile(diff, 2.5) * 100
                        r[f'diff_hi_{bname}'] = np.percentile(diff, 97.5) * 100
                        r[f'ratio_{bname}'] = p / bp if bp > 0 else np.nan
                        if stratum == 'all':
                            tab = [[int(csub[col].sum()), len(csub) - int(csub[col].sum())],
                                   [int(bsub[col].sum()), len(bsub) - int(bsub[col].sum())]]
                            tests.append({'variant': variant, 'label': k, 'category_v2': cat, 'baseline': bname,
                                          'p_fisher': fisher_exact(tab)[1], 'too_rare': npos < MIN_POS})
                    rows.append(r)
    prev = pd.DataFrame(rows)
    prev.round(4).to_csv(RES / 'prevalence.csv', index=False)
    t = pd.DataFrame(tests)
    ok = ~t['too_rare']
    t['q_bh'] = np.nan
    t.loc[ok, 'q_bh'] = multipletests(t.loc[ok, 'p_fisher'], method='fdr_bh')[1]
    t.to_csv(RES / 'qvalues.csv', index=False)
    main = prev[(prev['stratum'] == 'all') & (prev['variant'] == 'all')]
    pd.set_option('display.width', 220)
    print(main[['label', 'category_v2', 'n', 'positives', 'share', 'ci_lo', 'ci_hi', 'diff_pp_baseline_all',
                'ratio_baseline_all', 'diff_pp_baseline_nosing']].round(3).to_string(index=False))
    print('tests', len(t), 'significant q<0.05:', int((t['q_bh'] < 0.05).sum()))


if __name__ == '__main__':
    {'validate': validate, 'prevalence': prevalence}[sys.argv[1]]()
