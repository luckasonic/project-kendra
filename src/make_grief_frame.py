'''grief frame for f6: 150 ai_partners texts in 4 strata (about 37-38 each): days 0..13 after each of the three
gpt-4o events, and control dates more than 21 days from all 8 events. min 15 words, one text per author,
excludes texts already in the main label frame, seed 42. writes data/grief_frame.parquet and 3 blind batches
data/grief_batches/grief_01..03.csv (id + text, shuffled).

usage: python src/make_grief_frame.py [--test]
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_frame import truncate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
N = {'event1': 37, 'event2': 37, 'event3': 38, 'control': 38}
CONFIRM = {'event1': '2025-08-07', 'event2': '2026-01-29', 'event3': '2026-02-13'}


def main():
    test = '--test' in sys.argv
    src = ROOT / 'data' / ('sample_50k.parquet' if test else 'clean.parquet')
    df = pd.read_parquet(src, columns=['id', 'category_v2', 'subreddit', 'author', 'created_dt', 'n_words', 'text'])
    df = df[(df['category_v2'] == 'ai_partners') & (df['n_words'] >= 15) & df['text'].notna()]
    # the grief frame was drawn before frame phase 3 existed: exclude only phases 1-2 so it stays reproducible
    lf = pd.read_parquet(ROOT / 'data' / 'label_frame.parquet', columns=['id', 'phase'])
    used = set(lf.loc[lf['phase'] <= 2, 'id'])
    df = df[~df['id'].isin(used)]
    day = df['created_dt'].dt.floor('D')
    ev = pd.read_csv(ROOT / 'data' / 'events.csv', parse_dates=['date'])
    far = np.ones(len(df), dtype=bool)
    for d in ev['date']:
        far &= np.abs((day - d).dt.days.to_numpy()) > 21
    strata = {k: df[(day >= pd.Timestamp(v)) & (day <= pd.Timestamp(v) + pd.Timedelta(days=13))] for k, v in CONFIRM.items()}
    strata['control'] = df[far]
    parts = []
    for k, g in strata.items():
        g = g.sample(frac=1, random_state=SEED).drop_duplicates('author').head(N[k] if not test else 5).copy()
        g['stratum'] = k
        parts.append(g)
    fr = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    fr = fr[~fr['author'].duplicated()] if not test else fr
    fr['text_cut'] = fr['text'].map(truncate)
    print(fr['stratum'].value_counts().to_dict(), 'rows', len(fr), 'mean chars', round(fr['text_cut'].str.len().mean()))
    if test:
        print('test ok, nothing written')
        return
    fr['batch'] = fr.index // 50 + 1
    fr.to_parquet(ROOT / 'data' / 'grief_frame.parquet', index=False)
    out = ROOT / 'data' / 'grief_batches'
    out.mkdir(exist_ok=True)
    (ROOT / 'data' / 'grief_out').mkdir(exist_ok=True)
    for b, g in fr.groupby('batch'):
        g[['id', 'text_cut']].rename(columns={'text_cut': 'text'}).to_csv(out / f'grief_{b:02d}.csv', index=False)


if __name__ == '__main__':
    main()
