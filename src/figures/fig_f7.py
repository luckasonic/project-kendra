'''f7: intensity per member vs concentration. per subreddit (mental-health subreddits excluded: only ai-related
posts were kept, so a per-subscriber rate is meaningless there):
x = posts per 1,000 subscribers per month, pooled over months (sum of records / sum of monthly median subscribers,
forward-filled; months before the first subscriber value dropped), 95% ci from a bootstrap over months;
y = share of the subreddit's records written by its 50 most active authors; size = distinct authors.
writes results/f7_intensity.csv.'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
N_BOOT = 2000
POS = {'MyBoyfriendIsAI': (10, 6, 'left'), 'MyGirlfriendIsAI': (-12, 0, 'right'), 'BeyondThePromptAI': (10, 4, 'left'),
       'aipartners': (12, 9, 'left'), 'ArtificialSentience': (14, -9, 'left'), 'singularity': (0, 20, 'center'),
       'ArtificialInteligence': (26, 0, 'left'), 'artificial': (-16, 8, 'right')}


def main():
    d = pd.read_parquet(ROOT / 'data' / 'clean.parquet',
                        columns=['subreddit', 'category_v2', 'author', 'created_dt', 'subreddit_subscribers'])
    d = d[d['category_v2'] != 'mental_health']
    d['m'] = d['created_dt'].dt.to_period('M')
    rec = d.groupby(['subreddit', 'm']).size().unstack()
    subs = d.dropna(subset=['subreddit_subscribers']).groupby(['subreddit', 'm'])['subreddit_subscribers'].median().unstack()
    subs = subs.reindex(columns=rec.columns).ffill(axis=1)
    rng = np.random.default_rng(SEED)
    rows = []
    for sr in rec.index:
        ok = subs.loc[sr].notna() & rec.loc[sr].notna()
        r, s = rec.loc[sr, ok].to_numpy(), subs.loc[sr, ok].to_numpy()
        val = r.sum() / s.sum() * 1000
        idx = rng.integers(0, len(r), (N_BOOT, len(r)))
        boots = r[idx].sum(axis=1) / s[idx].sum(axis=1) * 1000
        g = d[d['subreddit'] == sr]
        top50 = g['author'].value_counts().head(50).sum() / len(g)
        rows.append({'subreddit': sr, 'category_v2': g['category_v2'].iloc[0], 'months': int(ok.sum()),
                     'posts_per_1k_subs_month': val, 'lo': np.percentile(boots, 2.5), 'hi': np.percentile(boots, 97.5),
                     'top50_share': top50, 'authors': g['author'].nunique(), 'records': len(g)})
    t = pd.DataFrame(rows).sort_values('posts_per_1k_subs_month', ascending=False)
    t.round(4).to_csv(ROOT / 'results' / 'f7_intensity.csv', index=False)
    print(t.round(3).to_string(index=False))

    fig, ax = new_fig(h=4.1)
    amax = t['authors'].max()
    for _, r in t.iterrows():
        hl = r['category_v2'] == 'ai_partners'
        col = HIGHLIGHT if hl else GREY
        ax.plot([r['lo'], r['hi']], [r['top50_share'] * 100] * 2, color=col, lw=1, alpha=0.6, zorder=2)
        ax.scatter(r['posts_per_1k_subs_month'], r['top50_share'] * 100, s=30 + 500 * np.sqrt(r['authors'] / amax),
                   color=col, alpha=0.9, linewidth=0, zorder=3)
        dx, dy, ha = POS.get(r['subreddit'], (10, 0, 'left'))
        ax.annotate(f"r/{r['subreddit']}", (r['posts_per_1k_subs_month'], r['top50_share'] * 100), xytext=(dx, dy),
                    textcoords='offset points', fontsize=7.4, ha=ha, va='center', color=INK,
                    fontweight='bold' if hl else 'normal')
    ax.set_xscale('log')
    ax.minorticks_off()
    ax.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    ax.set_xlim(t['lo'].min() / 3, t['hi'].max() * 4)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 20, 40, 60, 80], ['0%', '20%', '40%', '60%', '80%'])
    ax.set_xlabel('posts and comments per 1,000 subscribers per month (log scale)')
    ax.set_ylabel('share written by the 50 most active authors')
    ax.grid(axis='x', color='#E6E8EC', lw=0.6)

    tt = t.set_index('subreddit')
    ar = tt.loc['artificial']
    p = t[t['category_v2'] == 'ai_partners']
    g = t[t['category_v2'] == 'general_ai']
    rmin = p['posts_per_1k_subs_month'].min() / ar['posts_per_1k_subs_month']
    rmax = p['posts_per_1k_subs_month'].max() / ar['posts_per_1k_subs_month']
    th = headline(fig, f'Per member, AI-partner forums are {rmin:.0f}-{rmax:.0f}x busier than r/artificial',
                  f"And a few voices dominate: their top 50 authors write {p['top50_share'].min() * 100:.0f}-"
                  f"{p['top50_share'].max() * 100:.0f}% of posts, vs {g['top50_share'].min() * 100:.0f}-"
                  f"{g['top50_share'].max() * 100:.0f}% in general AI. Bubble size: number of authors.", wrap=70)
    fig.subplots_adjust(top=th - 0.03, bottom=0.15, left=0.1, right=0.97)
    source_note(fig, 'Line: 95% range (bootstrap over months). Mental-health subreddits left out: only AI posts were kept there.')
    print(save(fig, 'fig_f7_intensity'))


if __name__ == '__main__':
    main()
