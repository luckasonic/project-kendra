'''event study for f5.

metric for a date t and category c: r_c(t) = mean daily records in days t..t+7 / mean in days t-14..t-1.
relative metric: rel_c(t) = r_c(t) / r_general_ai(t)  (removes reddit-wide swings). for general_ai: raw r.
placebo: rel_c on every date with full windows that is more than 14 days from any of the 8 events.
empirical p = (1 + #placebo >= real) / (1 + n placebo); benjamini-hochberg over the 8 events per category.
ci: block bootstrap (3-day blocks) within the pre and post windows, same blocks for c and general_ai.
leave-one-subreddit-out for ai_partners.

usage: python src/event_study.py [--test]   (--test uses data/sample_50k.parquet, writes nothing)
outputs: results/f5_events.csv, results/f5_placebo_summary.csv, results/f5_loo.csv, results/f5_daily.csv
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
PRE, POST = 14, 8  # days t-14..t-1 and t..t+7
BLOCK = 3
N_BOOT = 2000
CATS = ['ai_partners', 'ai_sentience', 'mental_health', 'general_ai']


def window_ratio(s, t):
    i = s.index.get_loc(t)
    return s.iloc[i:i + POST].mean() / s.iloc[i - PRE:i].mean()


def rel(daily, cat, t):
    r = window_ratio(daily[cat], t)
    return r if cat == 'general_ai' else r / window_ratio(daily['general_ai'], t)


def block_idx(n, rng):
    starts = rng.integers(0, n - BLOCK + 1, int(np.ceil(n / BLOCK)))
    return np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]


def boot_ci(daily, cat, t, rng):
    i = daily.index.get_loc(t)
    pre = daily.iloc[i - PRE:i]
    post = daily.iloc[i:i + POST]
    vals = []
    for _ in range(N_BOOT):
        a, b = pre.iloc[block_idx(PRE, rng)], post.iloc[block_idx(POST, rng)]
        rc = b[cat].mean() / a[cat].mean()
        if cat != 'general_ai':
            rc /= b['general_ai'].mean() / a['general_ai'].mean()
        vals.append(rc)
    return np.percentile(vals, [2.5, 97.5])


def main():
    test = '--test' in sys.argv
    src = ROOT / 'data' / ('sample_50k.parquet' if test else 'clean.parquet')
    df = pd.read_parquet(src, columns=['category_v2', 'subreddit', 'created_dt'])
    df['day'] = df['created_dt'].dt.floor('D')
    days = pd.date_range(df['day'].min(), df['day'].max(), freq='D')
    daily = df.groupby(['day', 'category_v2']).size().unstack(fill_value=0).reindex(days, fill_value=0)
    ev = pd.read_csv(ROOT / 'data' / 'events.csv', parse_dates=['date'])
    valid = days[PRE:len(days) - POST + 1]
    near = np.zeros(len(valid), dtype=bool)
    for d in ev['date']:
        near |= np.abs((valid - d).days) <= 14
    placebo_days = valid[~near]
    rng = np.random.default_rng(SEED)

    rows, plac = [], []
    for cat in CATS:
        pv = np.array([rel(daily, cat, t) for t in placebo_days])
        plac.append({'category_v2': cat, 'n_placebo': len(pv), 'p2_5': np.percentile(pv, 2.5),
                     'median': np.median(pv), 'p97_5': np.percentile(pv, 97.5)})
        for _, e in ev.iterrows():
            r = rel(daily, cat, e['date'])
            lo, hi = boot_ci(daily, cat, e['date'], rng)
            rows.append({'date': e['date'].date(), 'event': e['short'], 'hypothesis': e['hypothesis'],
                         'category_v2': cat, 'ratio': r, 'ci_lo': lo, 'ci_hi': hi,
                         'placebo_pct': (pv < r).mean() * 100, 'p_emp': (1 + (pv >= r).sum()) / (1 + len(pv))})
    res = pd.DataFrame(rows)
    res['q_bh'] = res.groupby('category_v2')['p_emp'].transform(lambda p: multipletests(p, method='fdr_bh')[1])
    plac = pd.DataFrame(plac)

    # leave-one-subreddit-out for ai_partners on the 3 confirmatory events
    loo = []
    subs = sorted(df.loc[df['category_v2'] == 'ai_partners', 'subreddit'].unique())
    gen = daily['general_ai']
    for drop in subs:
        part = df[(df['category_v2'] == 'ai_partners') & (df['subreddit'] != drop)].groupby('day').size()
        d2 = pd.DataFrame({'ai_partners': part.reindex(days, fill_value=0), 'general_ai': gen})
        for _, e in ev[ev['hypothesis'].str.startswith('confirmatory')].iterrows():
            loo.append({'dropped': drop, 'date': e['date'].date(), 'event': e['short'],
                        'ratio': rel(d2, 'ai_partners', e['date'])})
    loo = pd.DataFrame(loo)

    pd.set_option('display.width', 200)
    print(res[res['category_v2'] == 'ai_partners'].round(3).to_string(index=False))
    print(plac.round(3).to_string(index=False))
    print(loo.pivot(index='dropped', columns='event', values='ratio').round(2).to_string())
    if test:
        print('test ok, nothing written')
        return
    res.round(4).to_csv(ROOT / 'results' / 'f5_events.csv', index=False)
    plac.round(4).to_csv(ROOT / 'results' / 'f5_placebo_summary.csv', index=False)
    loo.round(4).to_csv(ROOT / 'results' / 'f5_loo.csv', index=False)
    daily.index.name = 'day'
    daily.to_csv(ROOT / 'results' / 'f5_daily.csv')


if __name__ == '__main__':
    main()
