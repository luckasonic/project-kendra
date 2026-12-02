'''f10: is spiral talk rewarded, and who writes it? r/ArtificialSentience labelled posts: mean score and mean direct
replies (spiral vs critical vs other; bootstrap 95% ci of the mean), and the author's number of posts in the forum
(spiral vs other; median, bootstrap ci). p-values (mann-whitney) from results/deep_reception.csv and
deep_tenure_test.csv, bh q-values over the 4 tests from deep_f10_qvalues.csv. writes results/f10_summary.csv.'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
N_BOOT = 2000


def boot(x, fn, rng):
    x = np.asarray(x)
    v = [fn(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return fn(x), np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    rng = np.random.default_rng(SEED)
    rt = pd.read_csv(ROOT / 'results' / 'deep_reception_texts.csv')
    tt = pd.read_csv(ROOT / 'results' / 'deep_tenure_texts.csv')
    rec = pd.read_csv(ROOT / 'results' / 'deep_reception.csv')
    ten = pd.read_csv(ROOT / 'results' / 'deep_tenure_test.csv').iloc[0]
    rec = rec[rec['subset'] == 'all'].set_index('group')

    rows = []
    for m in ['score', 'replies']:
        for g in ['spiral', 'critical', 'other']:
            v, lo, hi = boot(rt.loc[rt['group'] == g, m], np.mean, rng)
            rows.append({'measure': f'mean_{m}', 'group': g, 'value': v, 'lo': lo, 'hi': hi,
                         'n': int((rt['group'] == g).sum())})
    for g in ['spiral', 'other']:
        v, lo, hi = boot(tt.loc[tt['group'] == g, 'author_records'], np.median, rng)
        rows.append({'measure': 'median_author_posts', 'group': g, 'value': v, 'lo': lo, 'hi': hi,
                     'n': int((tt['group'] == g).sum())})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(ROOT / 'results' / 'f10_summary.csv', index=False)
    print(t.round(2).to_string(index=False))

    fig, axes = new_fig(h=3.2, ncols=3, gridspec_kw={'wspace': 0.55})
    names = {'spiral': 'Spiral', 'critical': 'Critical', 'other': 'Other'}
    panels = [('mean_score', 'Average score', ['spiral', 'critical', 'other'], f"p = {rec.loc['spiral', 'score_p_mw']:.2f}"),
              ('mean_replies', 'Average direct replies', ['spiral', 'critical', 'other'],
               f"p = {rec.loc['spiral', 'replies_p_mw']:.2f}"),
              ('median_author_posts', "Author's posts (median)", ['spiral', 'other'],
               'p < 0.001' if ten['p_mw_records'] < 0.001 else f"p = {ten['p_mw_records']:.3f}")]
    for ax, (meas, title, groups, ptxt) in zip(axes, panels):
        sub = t[t['measure'] == meas].set_index('group')
        for i, g in enumerate(groups):
            y = len(groups) - 1 - i
            r = sub.loc[g]
            ax.barh(y, r['value'], height=0.6, color=HIGHLIGHT if g == 'spiral' else GREY)
            ax.plot([r['lo'], r['hi']], [y, y], color=INK, lw=0.9)
            ax.text(r['hi'] * 1.04 + 0.02, y, f"{r['value']:.1f}" if meas != 'median_author_posts' else f"{r['value']:.0f}",
                    va='center', fontsize=8, fontweight='bold', color=INK)
        ax.set_yticks(range(len(groups)), [names[g] for g in groups[::-1]], fontsize=8)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='y', visible=False)
        ax.set_xlim(0, sub['hi'].max() * 1.35)
        ax.set_title(title, fontsize=8.3, loc='left', fontweight='bold', color=INK, pad=14)
        ax.text(0, 1.01, ptxt + ', spiral vs other', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.8,
                color=MUTED)

    m = t[t['measure'] == 'median_author_posts'].set_index('group')['value']
    q = pd.read_csv(ROOT / 'results' / 'deep_f10_qvalues.csv').set_index('test')
    ratio = m['spiral'] / m['other']
    sig_posts = q.loc['author_posts', 'q_bh'] < 0.05
    sig_score = q.loc['score', 'q_bh'] < 0.05
    title = (f'Spiral posts get no extra applause. Their authors post {ratio:.1f}x as much' if sig_posts and not sig_score
             else 'Spiral posts: no clear difference in applause or in who writes them')
    th = headline(fig, title,
                  f"r/ArtificialSentience. No significant difference in score or replies (p = {q.loc['score', 'p']:.2f}, "
                  f"{q.loc['replies', 'p']:.2f}), not newer members. Authors: median {m['spiral']:.0f} posts vs {m['other']:.0f} "
                  + (f"(q < 0.001)." if q.loc['author_posts', 'q_bh'] < 0.001 else f"(q = {q.loc['author_posts', 'q_bh']:.2f})."), wrap=70)
    fig.subplots_adjust(top=th - 0.11, bottom=0.17, left=0.08, right=0.97)
    source_note(fig, f"Labelled posts: {int(rec.loc['spiral', 'n'])} spiral, {int(rec.loc['critical', 'n'])} critical, "
                     f"{int(rec.loc['other', 'n'])} other. Lines: 95% bootstrap range. Mann-Whitney tests.")
    print(save(fig, 'fig_f10_reception'))


if __name__ == '__main__':
    main()
