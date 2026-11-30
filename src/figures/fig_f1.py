'''f1: dataset map. one bubble per subreddit: x = distinct authors (log), y = records per author (log),
area = records. ai-partner subreddits highlighted. writes results/f1_dataset_map.csv.'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# label offsets in points (dx, dy, ha) where the default would collide
POS = {'MyGirlfriendIsAI': (0, -12, 'center'), 'BeyondThePromptAI': (8, 9, 'left'),
       'ArtificialInteligence': (0, -26, 'center'), 'singularity': (0, 36, 'center'),
       'artificial': (-16, 0, 'right'), 'MyBoyfriendIsAI': (14, 6, 'left')}


def main():
    df = pd.read_parquet(ROOT / 'data' / 'clean.parquet', columns=['subreddit', 'category_v2', 'author'])
    t = df.groupby(['subreddit', 'category_v2']).agg(records=('author', 'size'), authors=('author', 'nunique')).reset_index()
    t['records_per_author'] = t['records'] / t['authors']
    t = t.sort_values('records', ascending=False)
    t.round(2).to_csv(ROOT / 'results' / 'f1_dataset_map.csv', index=False)

    fig, ax = new_fig(h=4.3)
    smax = t['records'].max()
    for _, r in t.iterrows():
        hl = r['category_v2'] == 'ai_partners'
        size = 2200 * r['records'] / smax + 25
        ax.scatter(r['authors'], r['records_per_author'], s=size, color=HIGHLIGHT if hl else GREY,
                   alpha=0.85 if hl else 0.7, linewidth=0, zorder=3 if hl else 2)
        off = np.sqrt(size) / 2 + 3
        dx, dy, ha = POS.get(r['subreddit'], (off * 0.75, off * 0.55, 'left'))
        ax.annotate(f"r/{r['subreddit']}", (r['authors'], r['records_per_author']), xytext=(dx, dy),
                    textcoords='offset points', fontsize=7.4, color=INK, ha=ha, va='center',
                    fontweight='bold' if hl else 'normal')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('people who wrote at least once (log scale)')
    ax.set_ylabel('posts and comments per person (log scale)')
    ax.set_yticks([1, 2, 5, 10, 20, 50], ['1', '2', '5', '10', '20', '50'])
    ax.set_xticks([1e3, 1e4, 1e5], ['1,000', '10,000', '100,000'])
    ax.set_ylim(1.2, 60)
    ax.set_xlim(t['authors'].min() / 2, t['authors'].max() * 3)
    ax.grid(axis='x', color='#E6E8EC', lw=0.6)
    ax.minorticks_off()

    top = t.set_index('subreddit')
    mb = top.loc['MyBoyfriendIsAI', 'records_per_author']
    ar = top.loc['artificial', 'records_per_author']
    th = headline(fig, f'Small crowd, loud voices: r/MyBoyfriendIsAI posts {mb / ar:.0f}x more per person',
                  f"Bubble = subreddit, size = all posts and comments ({t['records'].sum() / 1e6:.1f}M). "
                  f"Pink: AI-partner communities.", wrap=70)
    fig.subplots_adjust(top=th - 0.02, bottom=0.15, left=0.1)
    source_note(fig, 'Source: Reddit, 10 subreddits, May 2025 - Aug 2026.')
    print(save(fig, 'fig_f1_dataset_map'))
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
