'''self-check sample (replaces human validation): 80 texts from the labelling frame, 20 per category_v2, seed 42.
writes 2 blind batches data/selfcheck_batches/selfcheck_01.csv, _02.csv (id + text only, shuffled)
and data/selfcheck_ids.csv (id, category_v2) for the later agreement analysis.
a fresh labeller re-labels them without seeing data/label_out/.
'''
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
PER_CAT = 20


def main():
    frame = pd.read_parquet(ROOT / 'data' / 'label_frame.parquet', columns=['id', 'category_v2', 'text_cut', 'phase'])
    frame = frame[frame['phase'] == 1]  # drawn from the original 600-text frame; fixed so later phases do not change it
    s = frame.groupby('category_v2', group_keys=False).sample(PER_CAT, random_state=SEED)
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    out = ROOT / 'data' / 'selfcheck_batches'
    out.mkdir(exist_ok=True)
    (ROOT / 'data' / 'selfcheck_out').mkdir(exist_ok=True)
    for i in range(2):
        part = s.iloc[i * 40:(i + 1) * 40]
        part[['id', 'text_cut']].rename(columns={'text_cut': 'text'}).to_csv(out / f'selfcheck_{i + 1:02d}.csv', index=False)
    s[['id', 'category_v2']].to_csv(ROOT / 'data' / 'selfcheck_ids.csv', index=False)
    print(s['category_v2'].value_counts().to_dict(), 'rows', len(s))


if __name__ == '__main__':
    main()
