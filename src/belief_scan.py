'''scan ALL clean records for ai-consciousness talk (no labels needed) and write aggregate tables.

usage (from the project root, after src/belief_semantic.py flags):
    python src/belief_scan.py
needs data/belief_flags.parquet from src/belief_semantic.py. writes results/belief_*.csv (aggregates only).
'''
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from belief_common import CATS, MIN_CELL, THEME_RE, strip_noise

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
SEED = 42
N_BOOT = 1000
MIN_BOTH = 3  # crossover: an author needs this many records in each of the two communities


def author_boot(g, rng):
    '''g: one row per author with k (candidate records) and n (records). pooled share + 95% ci over authors.'''
    k, n = g['k'].to_numpy(), g['n'].to_numpy()
    shares = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))
        shares.append((w @ k) / (w @ n))
    return k.sum() / n.sum(), *np.percentile(shares, [2.5, 97.5])


def reach(d, rng):
    rows = []
    for c in CATS:
        x = d[d['category_v2'] == c]
        if not len(x):
            continue
        g = x.groupby('author')['cand'].agg(k='sum', n='size')
        share, lo, hi = author_boot(g, rng)
        rows.append({'category_v2': c, 'records': len(x), 'authors': len(g), 'cand_records': int(g['k'].sum()),
                     'cand_authors': int((g['k'] > 0).sum()), 'share_records': share, 'lo': lo, 'hi': hi,
                     'share_authors': (g['k'] > 0).mean()})
    return pd.DataFrame(rows)


def monthly(d):
    m = d.assign(month_=d['created_dt'].dt.strftime('%Y-%m'))
    out = m.groupby(['category_v2', 'month_'])['cand'].agg(cand='sum', records='size').reset_index()
    out['share'] = out['cand'] / out['records']
    return out.rename(columns={'month_': 'month'})


def themes(d):
    '''share of records containing each theme: consciousness talk vs other records of the same community.'''
    rows = []
    for c in CATS:
        x = d[d['category_v2'] == c]
        cand, other = x[x['cand']], x[~x['cand']]
        if not len(cand):
            continue
        other = other.sample(min(len(other), 50_000), random_state=SEED)
        for name, part in [('consciousness', cand), ('other', other)]:
            t = part['text'].fillna('').map(strip_noise)
            for theme, rx in THEME_RE.items():
                rows.append({'category_v2': c, 'group': name, 'theme': theme, 'n': len(part),
                             'share': t.str.contains(rx, regex=True).mean()})
    return pd.DataFrame(rows)


def concentration(d):
    '''exact (full data): share of all records and of consciousness records written by the most active authors.'''
    rows = []
    for c in CATS:
        g = d[d['category_v2'] == c].groupby('author')['cand'].agg(k='sum', n='size').sort_values('n', ascending=False)
        if g['k'].sum() < MIN_CELL:
            continue
        for top in [0.01, 0.10]:
            head = g.head(max(1, int(round(top * len(g)))))
            rows.append({'category_v2': c, 'top': top, 'authors': len(g), 'share_all': head['n'].sum() / g['n'].sum(),
                         'share_cand': head['k'].sum() / g['k'].sum(), 'cand_records': int(g['k'].sum())})
    return pd.DataFrame(rows)


def crossover(d, rng):
    '''same people, two rooms: authors with >= MIN_BOTH records in both a and b; mean of their personal shares.'''
    g = d.groupby(['author', 'category_v2'])['cand'].agg(k='sum', n='size')
    g = g[g['n'] >= MIN_BOTH]
    wide = (g['k'] / g['n']).unstack()
    rows = []
    for a, b in permutations([c for c in CATS if c in wide.columns], 2):
        if CATS.index(a) > CATS.index(b):
            continue
        p = wide[[a, b]].dropna()
        if len(p) < MIN_CELL:
            rows.append({'room_a': a, 'room_b': b, 'authors': len(p)})
            continue
        v = p.to_numpy()
        diffs = [np.diff(v[rng.integers(0, len(v), len(v))].mean(0))[0] for _ in range(N_BOOT)]
        rows.append({'room_a': a, 'room_b': b, 'authors': len(p), 'share_a': v[:, 0].mean(), 'share_b': v[:, 1].mean(),
                     'diff_b_minus_a': v[:, 1].mean() - v[:, 0].mean(), 'diff_lo': np.percentile(diffs, 2.5),
                     'diff_hi': np.percentile(diffs, 97.5)})
    return pd.DataFrame(rows)


def replies(d):
    '''direct replies (by someone else) to consciousness records: do they stay on topic, and with what vocabulary?'''
    parents = d.loc[d['cand'], ['id', 'author', 'category_v2']].rename(columns={'author': 'p_author'})
    parents['key'] = parents['id'].astype(str).str.replace(r'^t[13]_', '', regex=True)
    r = d.dropna(subset=['parent_id'])
    r = r.assign(key=r['parent_id'].astype(str).str.replace(r'^t[13]_', '', regex=True))
    r = r.merge(parents[['key', 'p_author']], on='key', how='inner')
    r = r[r['author'] != r['p_author']]
    rows = []
    mech, said = list(THEME_RE)[0], list(THEME_RE)[1]
    for c in CATS:
        x = r[r['category_v2'] == c]
        n_par = int((parents['category_v2'] == c).sum())
        if len(x) < MIN_CELL:
            continue
        t = x['text'].fillna('').map(strip_noise)
        rows.append({'category_v2': c, 'parents': n_par, 'replies': len(x),
                     'parents_with_reply': x['key'].nunique() / n_par, 'reply_stays_on_topic': x['cand'].mean(),
                     'reply_uses_how_it_works': t.str.contains(THEME_RE[mech], regex=True).mean(),
                     'reply_cites_ai_words': t.str.contains(THEME_RE[said], regex=True).mean()})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    RES.mkdir(exist_ok=True)
    d = pd.read_parquet(ROOT / 'data' / 'clean.parquet',
                        columns=['id', 'parent_id', 'category_v2', 'author', 'created_dt', 'text'])
    flags = pd.read_parquet(ROOT / 'data' / 'belief_flags.parquet', columns=['id', 'cand'])
    d = d.merge(flags, on='id', validate='1:1')  # a --limit trial keeps only the embedded records
    for name, table in [('reach', reach(d, rng)), ('monthly', monthly(d)), ('themes', themes(d)),
                        ('concentration', concentration(d)), ('crossover', crossover(d, rng)), ('replies', replies(d))]:
        table.to_csv(RES / f'belief_{name}.csv', index=False)
        print(f'\n== {name}\n' + table.head(12).to_string(index=False))


if __name__ == '__main__':
    main()
