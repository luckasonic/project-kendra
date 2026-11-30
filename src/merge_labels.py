'''merge all data/label_out/batch_*.json into data/labels.parquet and check them.

checks: every frame id labelled exactly once, all keys present, values valid. fails loudly otherwise.
writes results/label_counts.csv: positives per label and category_v2 (all stances and sincere only).
'''
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LABELS = ['anthropomorphism', 'sentience_belief', 'attachment', 'dependence', 'isolation',
          'spiral', 'conspiracy', 'distress', 'model_grief']
STANCES = {'sincere', 'roleplay_or_jargon', 'critical_or_debunking', 'quoting_or_reporting', 'not_applicable'}
KEYS = ['id'] + LABELS + ['stance', 'confidence']


def load(folder, pattern):
    rows = []
    for p in sorted(folder.glob(pattern)):
        rows += json.loads(p.read_text(encoding='utf-8'))
    lab = pd.DataFrame(rows)
    missing = [k for k in KEYS if k not in lab.columns]
    assert not missing, f'missing keys {missing}'
    for k in LABELS:
        assert lab[k].isin([0, 1]).all(), f'bad values in {k}'
    assert lab['stance'].isin(STANCES).all(), 'bad stance'
    assert lab['confidence'].isin([1, 2, 3]).all(), 'bad confidence'
    assert not lab['id'].duplicated().any(), 'duplicate ids'
    return lab[KEYS]


def main():
    frame = pd.read_parquet(ROOT / 'data' / 'label_frame.parquet')
    lab = load(ROOT / 'data' / 'label_out', 'batch_*.json')
    extra = set(lab['id']) - set(frame['id'])
    absent = set(frame['id']) - set(lab['id'])
    assert not extra, f'{len(extra)} labelled ids not in frame'
    assert not absent, f'{len(absent)} frame ids not labelled'
    df = frame.merge(lab, on='id', validate='1:1')
    df.to_parquet(ROOT / 'data' / 'labels.parquet', index=False)

    allc = df.groupby('category_v2')[LABELS].sum().T
    sinc = df[df['stance'] == 'sincere'].groupby('category_v2')[LABELS].sum().T.add_suffix('_sincere')
    counts = allc.join(sinc)
    counts['total'] = allc.sum(axis=1)
    counts.index.name = 'label'
    counts.to_csv(ROOT / 'results' / 'label_counts.csv')
    print('rows', len(df))
    print(counts.to_string())
    st = df.groupby('category_v2')['stance'].value_counts().unstack(fill_value=0)
    st.to_csv(ROOT / 'results' / 'stance_counts.csv')
    print(st.to_string())


if __name__ == '__main__':
    main()
