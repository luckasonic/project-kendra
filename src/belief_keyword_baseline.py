'''generate full-data belief figures using the existing keyword baseline.

usage: python src/belief_keyword_baseline.py
'''
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from belief_common import is_candidate  # noqa: E402


def main():
    data = ROOT / 'data'
    records = pd.read_parquet(data / 'clean.parquet', columns=['id', 'text'])
    candidates = records['text'].fillna('').map(is_candidate).astype(bool)
    flags = records[['id']].assign(cand=candidates)
    flags.to_parquet(data / 'belief_flags.parquet', index=False)

    definition = (
        'Keyword baseline: one sentence contains both a consciousness term and an AI reference.'
    )
    note = f'Full dataset: {len(records):,} cleaned records. Mental health: AI-related only.'
    (data / 'belief_method.json').write_text(
        json.dumps({'definition': definition, 'note': note}), encoding='utf-8'
    )
    print(f'{int(candidates.sum()):,} of {len(records):,} records matched the keyword baseline.')

    for script in ('src/belief_scan.py', 'src/figures/fig_belief.py'):
        subprocess.run([sys.executable, script], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()