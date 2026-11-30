'''build the labelling frame: 150 random texts per category_v2 (600, batches 1-12) plus 250 more per category (1,000, batches 13-32).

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
PER_CAT = (150, 400)  # original frame, extension (2026-11-29: +20 batches)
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
    phase 2 = next draws up to per_cat[1] (extension, batches 13-32). same seed, so phase 1 never changes.'''
    df = df[(df['n_words'] >= MIN_WORDS) & df['text'].notna()]
    p1, p2 = [], []
    for cat, g in df.groupby('category_v2'):
        g = g.sample(frac=1, random_state=SEED).drop_duplicates('author')
        if len(g) < per_cat[1]:
            raise SystemExit(f'{cat}: only {len(g)} distinct authors')
        p1.append(g.head(per_cat[0]))
        p2.append(g.iloc[per_cat[0]:per_cat[1]])
    frames, start = [], 0
    for phase, parts in [(1, p1), (2, p2)]:
        f = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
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
    frame = build(pd.read_parquet(src, columns=COLS), (60, 160) if test else PER_CAT)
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
