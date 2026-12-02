'''f4: is spiral talk concentrated among a few authors in r/ArtificialSentience?
the labelling frame draws the first 400 distinct authors from shuffled eligible rows (>= 15 words), so it is close
to a random sample of eligible POSTS (capped at one per author). hence the spiral-labelled texts are a sample of
spiral posts, and the share of them written by the top x% most active authors estimates the share of all spiral posts.
grey curve = exact concentration of all eligible posts; pink = estimated concentration of spiral posts (bootstrap band).
writes results/f4_concentration.csv.'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, LIGHT, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
N_BOOT = 2000


def main():
    c = pd.read_parquet(ROOT / 'data' / 'clean.parquet', columns=['category_v2', 'author', 'n_words', 'text'])
    c = c[(c['category_v2'] == 'ai_sentience') & (c['n_words'] >= 15) & c['text'].notna()]
    act = c.groupby('author').size().sort_values(ascending=False)
    n_auth = len(act)
    pct = pd.Series(np.arange(1, n_auth + 1) / n_auth, index=act.index)  # 0..1, most active first
    cum_posts = act.cumsum() / act.sum()

    lab = pd.read_parquet(ROOT / 'data' / 'labels.parquet')
    s = lab[lab['category_v2'] == 'ai_sentience'].copy()
    s['pct'] = s['author'].map(pct)
    sp = s[s['spiral'] == 1]
    grid = np.unique(np.concatenate([np.geomspace(1 / n_auth, 1, 200), [0.01, 0.1]]))

    def curve(p):
        return np.searchsorted(np.sort(p), grid, side='right') / len(p)

    est = curve(sp['pct'].to_numpy())
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        b = s.sample(len(s), replace=True, random_state=int(rng.integers(1e9)))
        bp = b.loc[b['spiral'] == 1, 'pct'].to_numpy()
        if len(bp):
            boots.append(curve(bp))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    posts_curve = np.interp(grid, pct.to_numpy(), cum_posts.to_numpy())

    rows = []
    for top in [0.01, 0.1]:
        i = np.where(np.isclose(grid, top))[0][0]
        top_sp = sp[sp['pct'] <= top]
        rows.append({'top_share_of_authors': top, 'n_authors': int(round(top * n_auth)),
                     'share_of_all_posts': posts_curve[i], 'share_of_spiral_posts': est[i],
                     'spiral_lo': lo[i], 'spiral_hi': hi[i], 'spiral_texts_in_sample': len(top_sp),
                     'sincere_share_of_their_spiral': (top_sp['stance'] == 'sincere').mean() if len(top_sp) else np.nan})
    res = pd.DataFrame(rows)
    res['spiral_total_in_sample'] = len(sp)
    res['authors_total'] = n_auth
    res.round(4).to_csv(ROOT / 'results' / 'f4_concentration.csv', index=False)
    print(res.round(3).to_string(index=False))

    t1, t10 = res.iloc[0], res.iloc[1]
    rows3 = {'Authors': [1, 9, 90],
             'All posts': [t1['share_of_all_posts'] * 100, (t10['share_of_all_posts'] - t1['share_of_all_posts']) * 100,
                           (1 - t10['share_of_all_posts']) * 100],
             'Spiral posts': [t1['share_of_spiral_posts'] * 100,
                              (t10['share_of_spiral_posts'] - t1['share_of_spiral_posts']) * 100,
                              (1 - t10['share_of_spiral_posts']) * 100]}
    cols = [HIGHLIGHT, LIGHT, '#DADDE3']
    fig, ax = new_fig(h=3.2)
    names = list(rows3)[::-1]
    for y, name in enumerate(names):
        left = 0
        for k, (v, col) in enumerate(zip(rows3[name], cols)):
            ax.barh(y, v, left=left, color=col, height=0.6, edgecolor='white', linewidth=1.5)
            if name != 'Authors' and k < 2 and v > 6:
                ax.text(left + v / 2, y, f'{v:.0f}%', ha='center', va='center', fontsize=8.5,
                        color='white' if k == 0 else INK, fontweight='bold')
            left += v
        if name != 'Authors':
            top10 = rows3[name][0] + rows3[name][1]
            ax.text(top10 + 1.5, y + 0.36, f'top 10% of authors: {top10:.0f}%', fontsize=7.5, color=INK, va='bottom')
    ax.text(0.5, names.index('Authors') + 0.36, 'top 1%', fontsize=7, color=HIGHLIGHT, va='bottom', fontweight='bold')
    ax.text(1, names.index('Authors') - 0.36, 'next 9%', fontsize=7, color=MUTED, va='top')
    ax.text(55, names.index('Authors'), 'the other 90% of authors', fontsize=7.5, color=INK, va='center', ha='center')
    ax.set_yticks(range(len(names)), names, fontsize=8.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', visible=False)
    ax.set_ylim(-0.5, 2.75)

    less = t10['spiral_hi'] < t10['share_of_all_posts']
    title = (f"Not a few loud accounts: the top 10% write {t10['share_of_spiral_posts'] * 100:.0f}% of the spiral talk"
             if less else f"One in ten authors writes {t10['share_of_spiral_posts'] * 100:.0f}% of the spiral talk")
    th = headline(fig, title,
                  f"r/ArtificialSentience. "
                  + (f"Same as their share of all posts ({t10['share_of_all_posts'] * 100:.0f}%); "
                     if t10['spiral_lo'] <= t10['share_of_all_posts'] <= t10['spiral_hi'] else
                     f"A bit less than their share of all posts ({t10['share_of_all_posts'] * 100:.0f}%); "
                     if t10['spiral_hi'] < t10['share_of_all_posts'] else
                     f"More than their share of all posts ({t10['share_of_all_posts'] * 100:.0f}%); ") +
                  f"{t10['sincere_share_of_their_spiral'] * 100:.0f}% of it reads as sincere.", wrap=70)
    fig.subplots_adjust(top=th - 0.05, bottom=0.17, left=0.15, right=0.96)
    source_note(fig, f"Spiral share estimated from {len(sp)} spiral posts in the labelled sample; top 10% range "
                     f"{t10['spiral_lo'] * 100:.0f}-{t10['spiral_hi'] * 100:.0f}% (95%). {n_auth:,} authors.")
    print(save(fig, 'fig_f4_concentration'))


if __name__ == '__main__':
    main()
