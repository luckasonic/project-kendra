'''deeper analyses that test the main message ('real but narrow: a few small, intense rooms').

usage: python src/deeper.py [--test]   (--test reads data/sample_50k.parquet, writes nothing)

1. rooms: author overlap between communities (clean data), and whether authors active in both
   ai sentience and general ai bring spiral talk into general ai (labelled general-ai texts).
2. fingerprint: share of each label and stance per community (labelled frame).
3. reception: score and direct replies of spiral vs other texts in ai sentience; mann-whitney + bootstrap ci
   of the median difference; also critical/debunking texts.
4. tenure: days since the author's first record in ai sentience at the time of the labelled text,
   spiral vs other; texts from before 2025-08-01 excluded (left-censoring of first records).
outputs: results/deep_*.csv
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
SEED = 42
N_BOOT = 2000
CATS = ['general_ai', 'ai_partners', 'ai_sentience', 'mental_health']
LABELS = ['anthropomorphism', 'attachment', 'spiral', 'distress', 'model_grief', 'sentience_belief']
STANCES = ['sincere', 'roleplay_or_jargon', 'critical_or_debunking', 'quoting_or_reporting', 'not_applicable']


def boot_median_diff(a, b, rng):
    d = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(N_BOOT)]
    return np.percentile(d, [2.5, 97.5])


def rooms(c, lab):
    a = c.groupby('author')['category_v2'].agg(set)
    rows = []
    for x in CATS:
        ax = a[a.apply(lambda s: x in s)]
        r = {'category_v2': x, 'authors': len(ax),
             'also_any_other': ax.apply(lambda s: len(s) > 1).mean()}
        for y in CATS:
            r[f'also_{y}'] = ax.apply(lambda s: y in s).mean() if y != x else np.nan
        rows.append(r)
    ov = pd.DataFrame(rows)
    # authors active in both sentience and general ai: their labelled general-ai texts
    both = set(a[a.apply(lambda s: {'ai_sentience', 'general_ai'} <= s)].index)
    g = lab[lab['category_v2'] == 'general_ai']
    gb = g[g['author'].isin(both)]
    s = lab[lab['category_v2'] == 'ai_sentience']
    sb = s[s['author'].isin(both)]
    from scipy.stats import fisher_exact
    tab = [[int(sb['spiral'].sum()), len(sb) - int(sb['spiral'].sum())],
           [int(gb['spiral'].sum()), len(gb) - int(gb['spiral'].sum())]]
    cross = pd.DataFrame([{'authors_both': len(both), 'general_texts_by_both': len(gb),
                           'general_spiral_by_both': int(gb['spiral'].sum()),
                           'sentience_texts_by_both': len(sb), 'sentience_spiral_by_both': int(sb['spiral'].sum()),
                           'p_fisher': fisher_exact(tab)[1],
                           'multi_category_authors_share': (a.apply(len) > 1).mean(), 'authors_total': len(a)}])
    return ov, cross


def fingerprint(lab):
    rows = []
    for cat, g in lab.groupby('category_v2'):
        r = {'category_v2': cat, 'n': len(g)}
        for k in LABELS:
            r[k] = g[k].mean()
        for st in STANCES:
            r[f'stance_{st}'] = (g['stance'] == st).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def reception(c, lab, rng):
    s = lab[lab['category_v2'] == 'ai_sentience'].copy()
    meta = c.set_index('id')[['score']]
    s['score'] = s['id'].map(meta['score'])
    # direct replies: comments whose parent is this text (t1_ for comments, t3_ for submissions)
    par = c.loc[c['category_v2'] == 'ai_sentience', 'parent_id'].dropna().str.split('_', n=1).str[-1]
    replies = par.value_counts()
    s['replies'] = s['id'].map(replies).fillna(0).astype(int)
    s['group'] = np.where(s['spiral'] == 1, 'spiral',
                          np.where(s['stance'] == 'critical_or_debunking', 'critical', 'other'))
    rows = []
    for t in ['comment', 'all']:
        st = s if t == 'all' else s[s['type'] == t]
        base = st[st['group'] == 'other']
        for grp in ['spiral', 'critical', 'other']:
            x = st[st['group'] == grp]
            r = {'subset': t, 'group': grp, 'n': len(x)}
            for m in ['score', 'replies']:
                r[f'{m}_median'] = x[m].median()
                r[f'{m}_mean'] = x[m].mean()
                if grp != 'other' and len(x) > 2:
                    r[f'{m}_p_mw'] = mannwhitneyu(x[m], base[m], alternative='two-sided').pvalue
                    lo, hi = boot_median_diff(x[m].to_numpy(), base[m].to_numpy(), rng)
                    r[f'{m}_meddiff_lo'], r[f'{m}_meddiff_hi'] = lo, hi
            rows.append(r)
    return pd.DataFrame(rows), s[['group', 'type', 'score', 'replies']]


def tenure(c, lab, rng):
    sc = c[c['category_v2'] == 'ai_sentience']
    first = sc.groupby('author')['created_dt'].min()
    total = sc.groupby('author').size()
    s = lab[lab['category_v2'] == 'ai_sentience'].copy()
    s['tenure_days'] = (s['created_dt'] - s['author'].map(first)).dt.days
    s['author_records'] = s['author'].map(total)
    s = s[s['created_dt'] >= '2025-08-01']
    s['group'] = np.where(s['spiral'] == 1, 'spiral', 'other')
    bins = [-1, 6, 30, 90, 10_000]
    names = ['first week', '1 week-1 month', '1-3 months', 'over 3 months']
    s['tenure_bin'] = pd.cut(s['tenure_days'], bins, labels=names)
    dist = s.groupby('group')['tenure_bin'].value_counts(normalize=True).unstack().reindex(columns=names)
    dist['n'] = s.groupby('group').size()
    a, b = s.loc[s['group'] == 'spiral', 'tenure_days'], s.loc[s['group'] == 'other', 'tenure_days']
    lo, hi = boot_median_diff(a.to_numpy(), b.to_numpy(), rng)
    test = pd.DataFrame([{'n_spiral': len(a), 'n_other': len(b), 'median_spiral': a.median(), 'median_other': b.median(),
                          'meddiff_lo': lo, 'meddiff_hi': hi, 'p_mw': mannwhitneyu(a, b).pvalue,
                          'share_first_month_spiral': (a <= 30).mean(), 'share_first_month_other': (b <= 30).mean(),
                          'median_records_spiral': s.loc[s['group'] == 'spiral', 'author_records'].median(),
                          'median_records_other': s.loc[s['group'] == 'other', 'author_records'].median(),
                          'p_mw_records': mannwhitneyu(s.loc[s['group'] == 'spiral', 'author_records'],
                                                       s.loc[s['group'] == 'other', 'author_records']).pvalue}])
    return dist, test, s[['group', 'tenure_days', 'author_records']]


def main():
    test = '--test' in sys.argv
    rng = np.random.default_rng(SEED)
    src = ROOT / 'data' / ('sample_50k.parquet' if test else 'clean.parquet')
    c = pd.read_parquet(src, columns=['id', 'type', 'category_v2', 'author', 'created_dt', 'score', 'parent_id'])
    lab = pd.read_parquet(ROOT / 'data' / 'labels.parquet')
    ov, cross = rooms(c, lab)
    fp = fingerprint(lab)
    rec, rec_raw = reception(c, lab, rng)
    dist, ten, ten_raw = tenure(c, lab, rng)
    pd.set_option('display.width', 220)
    for name, t in [('overlap', ov), ('cross', cross), ('fingerprint', fp), ('reception', rec),
                    ('tenure_dist', dist), ('tenure_test', ten)]:
        print('--', name)
        print(t.round(3).to_string())
    if test:
        print('test ok, nothing written')
        return
    ov.round(4).to_csv(RES / 'deep_overlap.csv', index=False)
    cross.to_csv(RES / 'deep_crossover.csv', index=False, float_format='%.6g')
    fp.round(4).to_csv(RES / 'deep_fingerprint.csv', index=False)
    rec.round(4).to_csv(RES / 'deep_reception.csv', index=False)
    rec_raw.to_csv(RES / 'deep_reception_texts.csv', index=False)
    dist.round(4).to_csv(RES / 'deep_tenure_dist.csv')
    ten.to_csv(RES / 'deep_tenure_test.csv', index=False, float_format='%.6g')
    ten_raw.to_csv(RES / 'deep_tenure_texts.csv', index=False)
    # benjamini-hochberg over the four spiral-vs-other tests in r/ArtificialSentience (f10)
    r_all = rec[(rec['subset'] == 'all') & (rec['group'] == 'spiral')].iloc[0]
    tests = pd.DataFrame({'test': ['score', 'replies', 'days_since_first_post', 'author_posts'],
                          'p': [r_all['score_p_mw'], r_all['replies_p_mw'], ten['p_mw'].iloc[0], ten['p_mw_records'].iloc[0]]})
    tests['q_bh'] = false_discovery_control(tests['p'], method='bh')
    tests.to_csv(RES / 'deep_f10_qvalues.csv', index=False, float_format='%.6g')
    print(tests.round(4).to_string())


if __name__ == '__main__':
    main()
