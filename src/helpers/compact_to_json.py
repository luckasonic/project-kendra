'''convert compact label lines to the json format of docs/labelling_prompt.md (saves tokens while labelling).

line format: <id> <9 digits> <stance letter> <confidence>
digits order: anthropomorphism sentience_belief attachment dependence isolation spiral conspiracy distress model_grief
stance letters: s sincere, r roleplay_or_jargon, c critical_or_debunking, q quoting_or_reporting, n not_applicable

usage: python src/helpers/compact_to_json.py data/label_out/batch_01.txt   -> data/label_out/batch_01.json
'''
import json
import sys
from pathlib import Path

LABELS = ['anthropomorphism', 'sentience_belief', 'attachment', 'dependence', 'isolation',
          'spiral', 'conspiracy', 'distress', 'model_grief']
STANCE = {'s': 'sincere', 'r': 'roleplay_or_jargon', 'c': 'critical_or_debunking',
          'q': 'quoting_or_reporting', 'n': 'not_applicable'}


def convert(path):
    path = Path(path)
    rows = []
    for ln in path.read_text(encoding='utf-8').split('\n'):
        if not ln.strip():
            continue
        i, d, s, c = ln.split()
        assert len(d) == 9 and set(d) <= {'0', '1'} and s in STANCE and c in '123', ln
        r = {'id': i}
        r.update({k: int(v) for k, v in zip(LABELS, d)})
        r['stance'] = STANCE[s]
        r['confidence'] = int(c)
        rows.append(r)
    out = path.with_suffix('.json')
    out.write_text(json.dumps(rows, indent=0), encoding='utf-8')
    print(out.name, len(rows), 'rows')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        convert(p)
