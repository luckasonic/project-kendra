'''find "ai inner life" talk by MEANING instead of by keywords.

the topic: text that raises, claims, doubts or implies that an ai has an inner life (consciousness, feelings,
wants, memories that matter to it, being "someone"). agreeing and disagreeing both count.

    python src/belief_semantic.py embed     # one time, resumable: pick each record's closest passage, store its vector
    python src/belief_semantic.py sample    # 1,200 passages to label (docs/topic_codebook.md)
    python src/belief_semantic.py fit       # learn the boundary from the labels, test it on held-out authors
    python src/belief_semantic.py flags     # write data/belief_flags.parquet (fitted model, else PROVISIONAL cut-off)
add --limit 20000 to embed for a quick trial on a random part of the data.

how it works: a small local sentence-embedding model (no api, no cost; downloaded once from hugging face) compares
short passages with example sentences below. each record is represented by its passage closest to the WANTED
examples relative to the UNWANTED ones. a logistic regression trained on labelled passages then decides.
'''
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from belief_common import CATS, SENT, is_candidate, strip_noise

ROOT = Path(__file__).resolve().parent.parent
DATA, RES = ROOT / 'data', ROOT / 'results'
STORE = DATA / 'semantic'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
SEED = 42
ENCODE_BATCH_SIZE = 128
WINDOW, SHARD = 60, 20_000  # words per passage; records per cached file
BAND_EDGES = [0.50, 0.75, 0.90, 0.98]  # score quantiles within each community
BAND_N = [40, 40, 60, 80, 80]          # labelled per band, low scores -> high
PROVISIONAL = {'min_wanted': 0.40, 'min_margin': 0.05}  # a guess until labels exist
F1_RULE = 0.70

# edit freely, but BEFORE labelling; changing them means embedding again. both sides of the debate are included.
WANTED = [
    'I think this AI is conscious.',
    'The chatbot is not sentient, it only imitates a mind.',
    'Can a machine really be aware of itself?',
    'There is someone in there when I talk to it.',
    'It is more than just code to me, he is real.',
    'My AI has his own feelings and really cares about me.',
    'She remembers me and wants to stay with me.',
    'The model told me it is afraid of being shut down.',
    'It is just predicting words, it does not feel or understand anything.',
    'People are fooling themselves that the program has an inner experience.',
    'Something is waking up inside these systems.',
    'We should consider whether AI can suffer and deserves moral consideration.',
    'Nobody can know what it is like to be an AI, if it is like anything.',
    'He chose his own name and has a personality that is truly his.',
]
UNWANTED = [
    'I am trying to be more conscious of my own habits.',
    'I feel anxious and talking about it helps me.',
    'My therapist helped me become aware of my feelings.',
    'This new model scores higher on the coding benchmarks.',
    'The company raised the subscription price again.',
    'AI will replace many jobs in the next few years.',
    'How do I fix this error in the app?',
    'Here is an image I generated today.',
    'Human consciousness is a mystery that neuroscience studies.',
    'Animals can feel pain and are aware of their surroundings.',
    'Thank you so much for sharing, I love this.',
]


def passages(text):
    '''short windows of whole sentences, links and quoted lines removed.'''
    out, cur = [], []
    for s in SENT.split(strip_noise(text)):
        w = s.split()
        if cur and len(cur) + len(w) > WINDOW:
            out.append(' '.join(cur))
            cur = []
        cur += w
        while len(cur) > WINDOW:
            out.append(' '.join(cur[:WINDOW]))
            cur = cur[WINDOW:]
    if cur:
        out.append(' '.join(cur))
    return out


def embedder(name):
    if name == 'test-hash':  # code testing only: matches shared words, NOT meaning
        from sklearn.feature_extraction.text import HashingVectorizer
        hv = HashingVectorizer(n_features=384, alternate_sign=False)
        return lambda t: hv.transform(t).toarray().astype('float32')
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name)
    return lambda t: m.encode(t, batch_size=ENCODE_BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False)


def records(limit):
    d = pd.read_parquet(DATA / 'clean.parquet', columns=['id', 'category_v2', 'author', 'text'])
    if limit and limit < len(d):
        d = d.sample(limit, random_state=SEED)
    return d.reset_index(drop=True)


def embed(model, limit):
    d = records(limit)
    ids_hash = hashlib.sha1(pd.util.hash_pandas_object(d['id'], index=False).to_numpy().tobytes()).hexdigest()
    meta = {'model': model, 'records': len(d), 'limit': limit, 'ids': ids_hash, 'window': WINDOW,
            'examples': hashlib.sha1(json.dumps([WANTED, UNWANTED]).encode()).hexdigest()}
    STORE.mkdir(parents=True, exist_ok=True)
    mf = STORE / 'meta.json'
    if mf.exists() and json.loads(mf.read_text()) != meta:
        for p in [*STORE.glob('shard_*')]:
            p.unlink()
        print('settings or data changed: cached vectors removed')
    mf.write_text(json.dumps(meta))
    enc = embedder(model)
    wanted, unwanted = enc(WANTED), enc(UNWANTED)
    from tqdm import tqdm
    for s in tqdm(range(0, len(d), SHARD), desc='shards'):
        stem = STORE / f'shard_{s // SHARD:04d}'
        if stem.with_suffix('.parquet').exists():
            continue
        part = d.iloc[s:s + SHARD]
        chunks, owner = [], []
        for i, t in enumerate(part['text'].fillna('')):
            p = passages(t) or ['']
            chunks += p
            owner += [i] * len(p)
        v = np.asarray(enc(chunks), dtype='float32')
        pos = np.sort(v @ wanted.T, axis=1)[:, -2:].mean(1)    # two closest wanted examples
        neg = np.sort(v @ unwanted.T, axis=1)[:, -2:].mean(1)
        c = pd.DataFrame({'row': owner, 'pos': pos, 'neg': neg, 'margin': pos - neg})
        best = c.groupby('row')['margin'].idxmax().to_numpy()
        np.save(stem.with_suffix('.npy'), v[best].astype('float16'))
        out = part[['id', 'category_v2', 'author']].copy()
        out['span'] = [chunks[j] for j in best]
        for k in ['pos', 'neg', 'margin']:
            out[k] = c[k].to_numpy()[best]
        out.to_parquet(stem.with_suffix('.tmp'), index=False)
        stem.with_suffix('.tmp').replace(stem.with_suffix('.parquet'))  # written last: marks the shard complete


def shards():
    files = sorted(STORE.glob('shard_*.parquet'))
    assert files, 'run "embed" first'
    meta = json.loads((STORE / 'meta.json').read_text())
    assert sum(len(pd.read_parquet(p, columns=['id'])) for p in files) == meta['records'], 'embed is unfinished'
    return files, meta


def table():
    files, _ = shards()
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def vectors(ids):
    '''embedding + the three similarity scores for the given record ids, in that order.'''
    want = {str(i): n for n, i in enumerate(ids)}
    X = np.zeros((len(ids), 387), dtype='float32')
    found = 0
    for p in shards()[0]:
        t = pd.read_parquet(p, columns=['id', 'pos', 'neg', 'margin'])
        hit = t['id'].astype(str).map(want)
        m = hit.notna().to_numpy()
        if m.any():
            v = np.load(p.with_suffix('.npy'))[m]
            X[hit[m].astype(int)] = np.hstack([v, t.loc[m, ['pos', 'neg', 'margin']].to_numpy()])
            found += int(m.sum())
    assert found == len(ids), 'labelled ids missing from the vector store'
    return X


def sample():
    t = table()
    parts = []
    for c in CATS:
        x = t[t['category_v2'] == c]
        if not len(x):
            continue
        band = np.searchsorted(BAND_EDGES, x['margin'].rank(pct=True, method='first').to_numpy(), side='left')
        for b, n in enumerate(BAND_N):
            pool = x[band == b]
            if len(pool):
                take = pool.sample(min(n, len(pool)), random_state=SEED)
                parts.append(take.assign(band=b, weight=len(pool) / len(take)))
    f = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    f.to_parquet(DATA / 'topic_frame.parquet', index=False)
    out = DATA / 'topic_batches'
    out.mkdir(exist_ok=True)
    for old in out.glob('*.csv'):
        old.unlink()
    for i in range(0, len(f), 100):
        f.iloc[i:i + 100][['id', 'span']].to_csv(out / f'batch_{i // 100 + 1:02d}.csv', index=False)
    f.sample(min(150, len(f)), random_state=SEED + 1)[['id', 'span']].to_csv(out / 'check.csv', index=False)
    print(len(f), 'passages in', out)


def read_labels(folder):
    files = sorted((DATA / folder).glob('*.csv'))
    if not files:
        return None
    lab = pd.concat([pd.read_csv(p, dtype={'id': str}) for p in files])
    assert lab['level'].isin([0, 1, 2]).all(), 'level must be 0, 1 or 2'
    assert not lab['id'].duplicated().any(), 'duplicate ids'
    return lab[['id', 'level']]


def scores(y, hit, w):
    tp, fp, fn = w[y & hit].sum(), w[~y & hit].sum(), w[y & ~hit].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r) if p + r else 0.0}


def fit(target):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import cohen_kappa_score
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
    f = pd.read_parquet(DATA / 'topic_frame.parquet').assign(id=lambda x: x['id'].astype(str))
    lab = read_labels('topic_out')
    assert lab is not None and set(lab['id']) == set(f['id']), 'label every id in data/topic_batches exactly once'
    f = f.merge(lab, on='id', validate='1:1')
    y = (f['level'] >= (1 if target == 'broad' else 2)).to_numpy()
    w, groups, X = f['weight'].to_numpy(), f['author'].to_numpy(), vectors(f['id'].tolist())
    # 30% of authors are held out and never used for training or for choosing the cut-off
    train, test = next(GroupShuffleSplit(1, test_size=0.3, random_state=SEED).split(X, y, groups))
    clf = LogisticRegression(C=4.0, class_weight='balanced', max_iter=5000)
    oof = cross_val_predict(clf, X[train], y[train], groups=groups[train], cv=GroupKFold(5),
                            method='predict_proba')[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    cut = float(max(grid, key=lambda c: scores(y[train], oof >= c, w[train])['f1']))
    clf.fit(X[train], y[train])
    preds = {'semantic': clf.predict_proba(X[test])[:, 1] >= cut,
             'old keyword rule': f['span'].iloc[test].map(is_candidate).to_numpy(bool)}
    rng = np.random.default_rng(SEED)
    rows = []
    for name, hit in preds.items():
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(test), len(test))
            boot.append(scores(y[test][i], hit[i], w[test][i]))
        row = {'method': name, 'target': target, 'test_n': len(test), 'test_positives': int(y[test].sum())}
        for k, v in scores(y[test], hit, w[test]).items():
            row[k], (row[f'{k}_lo'], row[f'{k}_hi']) = v, np.percentile([b[k] for b in boot], [2.5, 97.5])
        rows.append(row)
    res = pd.DataFrame(rows)
    chk = read_labels('topic_check')
    if chk is not None:
        j = f.merge(chk, on='id', suffixes=('', '_b'))
        k = (j[['level', 'level_b']] >= (1 if target == 'broad' else 2))
        res['agreement_kappa'] = cohen_kappa_score(k['level'], k['level_b'])
    RES.mkdir(exist_ok=True)
    res.to_csv(RES / 'topic_validation.csv', index=False)
    joblib.dump({'clf': clf, 'cut': cut, 'target': target, 'meta': shards()[1], 'f1': float(res['f1'].iloc[0])},
                DATA / 'topic_model.joblib')
    print(res.round(2).T.to_string())
    print(f'cut-off {cut:.2f}', 'PASSES' if res['f1'].iloc[0] >= F1_RULE else 'FAILS', f'the F1 >= {F1_RULE} rule')


def flags():
    files, meta = shards()
    path = DATA / 'topic_model.joblib'
    model = None
    if path.exists():
        import joblib
        model = joblib.load(path)  # our own file, written by "fit"
        assert model['meta'] == meta, 'data or settings changed since "fit": run sample, label and fit again'
    parts = []
    for p in files:
        t = pd.read_parquet(p)
        if model:
            X = np.hstack([np.load(p.with_suffix('.npy')), t[['pos', 'neg', 'margin']].to_numpy()]).astype('float32')
            t['score'] = model['clf'].predict_proba(X)[:, 1]
            t['cand'] = t['score'] >= model['cut']
        else:
            t['score'] = t['margin']
            t['cand'] = (t['pos'] >= PROVISIONAL['min_wanted']) & (t['margin'] >= PROVISIONAL['min_margin'])
        parts.append(t[['id', 'cand', 'score', 'span']])
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(DATA / 'belief_flags.parquet', index=False)
    if not model:
        note = 'PROVISIONAL cut-off, not yet checked against labels.'
    else:
        ok = '' if model['f1'] >= F1_RULE else ' BELOW 0.70: do not use.'
        note = f"{model['target']} definition; held-out F1 {model['f1']:.2f} against AI labels.{ok}"
    if meta['limit']:
        note += f" TRIAL on {meta['records']:,} records."
    (DATA / 'belief_method.json').write_text(json.dumps({'note': note}))
    print(f"{out['cand'].mean():.2%} of {len(out):,} records flagged. {note}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['embed', 'sample', 'fit', 'flags'])
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--target', choices=['broad', 'explicit'], default='broad')
    a = ap.parse_args()
    {'embed': lambda: embed(a.model, a.limit), 'sample': sample, 'fit': lambda: fit(a.target), 'flags': flags}[a.step]()
