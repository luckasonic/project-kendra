'''one command: embed, flag, scan, draw b1-b6, make both labelling frames.

    python src/run_belief.py                  # full data (embedding is the slow step; it resumes if stopped)
    python src/run_belief.py --limit 20000    # quick trial first
after labelling data/topic_batches: python src/belief_semantic.py fit, then run this again.
'''
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
limit = sys.argv[1:]
sem = 'src/belief_semantic.py'
first = [[sem, 'embed', *limit]]
if not (ROOT / 'data' / 'topic_model.joblib').exists():
    first.append([sem, 'sample'])  # never resample once a model has been fitted on the labels
for step in [*first, [sem, 'flags'], ['src/belief_scan.py'], ['src/figures/fig_belief.py'], ['src/belief_labels.py', 'frame']]:
    print('\n>>>', ' '.join(step), flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
