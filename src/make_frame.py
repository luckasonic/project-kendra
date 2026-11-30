'''build the labelling frame: 150 random texts per category_v2 (600, batches 1-12) plus 250 more per category (1,000, batches 13-32),
plus 450 more per category (1,800, batches 33-68), plus 300 more per category (1,200, batches 69-92), plus 625 more per category (2,500, batches 93-142), plus 625 more per category (2,500, batches 143-192).

usage:
    python src/make_frame.py --test   # from data/sample_50k.parquet, writes nothing
    python src/make_frame.py          # from data/clean.parquet

rules: min 15 words, one text per author per category (authors drawn at random), seed 42,
text whitespace collapsed and cut to 600 characters at a word boundary.
batch files hold only id + text (no subreddit or category), rows shuffled across categories.
'''
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
PER_CAT = (150, 400, 850, 1150, 1775, 2400)  # original frame, extensions: 2026-11-29 +20 batches, 2026-11-30 +36, +24, +50, +50
BATCH = 50
MAX_CHARS = 600
MIN_WORDS = 15
COLS = ['id', 'type', 'subreddit', 'category_v2', 'author', 'created_dt', 'thread_id', 'score', 'n_words', 'text']


def truncate(t):
    t = ' '.join(str(t).split())
    if len(t) <= MAX_CHARS:
        return t
    return t[:MAX_CHARS].rsplit(' ', 1)[0] + ' ...'


def build(df, per_cat=PER_CAT):
    '''phase 1 = first per_cat[0] draws per category (batches 1-12, the original frame);
    phase 2 = next draws up to per_cat[1] (batches 13-32); phase 3 up to per_cat[2] (batches 33-68); phase 4 up to per_cat[3] (batches 69-92); phase 5 up to per_cat[4] (batches 93-142); phase 6 up to per_cat[5] (batches 143-192).
    same seed, so earlier phases never change.'''
    df = df[(df['n_words'] >= MIN_WORDS) & df['text'].notna()]
    cuts = (0,) + tuple(per_cat)
    parts = [[] for _ in per_cat]
    for cat, g in df.groupby('category_v2'):
        g = g.sample(frac=1, random_state=SEED).drop_duplicates('author')
        if len(g) < per_cat[-1]:
            raise SystemExit(f'{cat}: only {len(g)} distinct authors')
        for i in range(len(per_cat)):
            parts[i].append(g.iloc[cuts[i]:cuts[i + 1]])
    frames, start = [], 0
    for phase, pp in enumerate(parts, 1):
        f = pd.concat(pp).sample(frac=1, random_state=SEED).reset_index(drop=True)
        f['batch'] = f.index // BATCH + 1 + start
        f['phase'] = phase
        start = f['batch'].max()
        frames.append(f)
    frame = pd.concat(frames, ignore_index=True)
    frame['text_cut'] = frame['text'].map(truncate)
    return frame


def main():
    test = '--test' in sys.argv
    src = ROOT / 'data' / ('sample_50k.parquet' if test else 'clean.parquet')
    frame = build(pd.read_parquet(src, columns=COLS), (60, 160, 300, 340, 360, 380) if test else PER_CAT)
    print(frame.groupby('category_v2').size().to_dict(), 'batches', frame['batch'].nunique(),
          'mean chars', round(frame['text_cut'].str.len().mean()), 'authors', frame['author'].nunique())
    print(frame.groupby('batch')['category_v2'].value_counts().unstack().head(3).to_string())
    if test:
        print('test ok, nothing written')
        return
    frame.to_parquet(ROOT / 'data' / 'label_frame.parquet', index=False)
    out = ROOT / 'data' / 'label_batches'
    out.mkdir(exist_ok=True)
    for b, g in frame.groupby('batch'):
        g[['id', 'text_cut']].rename(columns={'text_cut': 'text'}).to_csv(out / f'batch_{b:02d}.csv', index=False)
    (ROOT / 'data' / 'label_out').mkdir(exist_ok=True)


if __name__ == '__main__':
    main()
