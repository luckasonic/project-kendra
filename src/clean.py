'''clean the raw parquet: drop deleted authors and known bots, add category_v2 and baseline flags.

usage:
    python src/clean.py --test   # runs on a 50k random sample, writes nothing to data/
    python src/clean.py          # full data -> data/clean.parquet, data/sample_50k.parquet, results/cleaning_log.csv

notes (checked 2026-11-29):
- `text` already holds title + body for submissions; '[removed]'/'[deleted]' were blanked in hw2 preprocessing.
- deleted authors are stored as null (no '[deleted]' string in the file).
- bots: a fixed list of service accounts. 'name ends in bot' was NOT used: it also matches humans
  (e.g. names ending in 'robot'). the top 30 authors per category were checked by hand
  (data/top_authors_check.csv, not committed: usernames) and look human.
'''
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'ai_psychosis.parquet'
SEED = 42

BOTS = {
    'finddit-app',        # template 'first replies' in mental-health threads (hw3)
    'AmputatorBot', 'AutoModerator', 'haikusbot', 'RemindMeBot', 'sneakpeekbot',
    'WikiSummarizerBot', 'mod-bot-5000', 'MemestonkLiveBot', 'B0tRank', 'savevideo',
    'SaveVideo', 'VredditDownloader', 'TweetPoster', 'exclaim_bot', 'GPT-Answers',
}


def step_counts(df, step):
    c = df.groupby('category_v2').size().rename('rows').reset_index()
    c['step'] = step
    return c


def clean(df):
    df = df.copy()
    df['category_v2'] = df['category'].where(df['subreddit'] != 'BeyondThePromptAI', 'ai_partners')
    log = [step_counts(df, '0_start')]

    df = df[df['author'].notna()]
    log.append(step_counts(df, '1_drop_deleted_author'))

    df['is_bot'] = df['author'].isin(BOTS)
    df = df[~df['is_bot']]
    log.append(step_counts(df, '2_drop_bots'))

    df['baseline_all'] = df['category_v2'] == 'general_ai'
    df['baseline_nosing'] = df['baseline_all'] & (df['subreddit'] != 'singularity')

    log = pd.concat(log).pivot(index='step', columns='category_v2', values='rows')
    log['total'] = log.sum(axis=1)
    log['removed_this_step'] = (-log['total'].diff()).fillna(0).astype(int)
    return df, log


def main():
    test = '--test' in sys.argv
    df = pd.read_parquet(RAW)
    if test:
        df = df.sample(50_000, random_state=SEED)
    df, log = clean(df)
    print(log.to_string())
    print('rows kept:', len(df))
    if test:
        assert df['category_v2'].notna().all()
        assert not (df['subreddit'].eq('BeyondThePromptAI') & df['category_v2'].ne('ai_partners')).any()
        print('test ok, nothing written')
        return
    df.to_parquet(ROOT / 'data' / 'clean.parquet', index=False)
    # stratified 50k sample (proportional to category_v2 sizes), seed 42
    frac = 50_000 / len(df)
    sample = df.groupby('category_v2', group_keys=False).sample(frac=frac, random_state=SEED)
    sample.to_parquet(ROOT / 'data' / 'sample_50k.parquet', index=False)
    log.to_csv(ROOT / 'results' / 'cleaning_log.csv')
    print('clean rows', len(df), 'sample rows', len(sample))


if __name__ == '__main__':
    main()
