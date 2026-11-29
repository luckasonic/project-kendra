'''dataset totals for the report (raw and clean). writes results/dataset_summary.csv.'''
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def summary(path, name):
    d = pd.read_parquet(path, columns=['type', 'author', 'thread_id', 'created_dt', 'category_v2' if 'clean' in name else 'category'])
    cat = d.columns[-1]
    row = {'version': name, 'records': len(d), 'comments': int((d['type'] == 'comment').sum()),
           'submissions': int((d['type'] == 'submission').sum()), 'threads': d['thread_id'].nunique(),
           'authors': d['author'].nunique(), 'first': d['created_dt'].min(), 'last': d['created_dt'].max()}
    for c, n in d[cat].value_counts().items():
        row[f'records_{c}'] = n
    return row


def main():
    rows = [summary(ROOT / 'data' / 'ai_psychosis.parquet', 'raw'), summary(ROOT / 'data' / 'clean.parquet', 'clean')]
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'results' / 'dataset_summary.csv', index=False)
    print(t.T.to_string())


if __name__ == '__main__':
    main()
