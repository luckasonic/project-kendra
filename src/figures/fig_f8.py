'''f8: separate rooms. left: share of each community's authors who also post in general ai (for general ai:
in any other community). right: authors active in both ai sentience and general ai - share of their labelled
posts with spiral language in each room (wilson 95% ci). reads results/deep_overlap.csv, deep_crossover.csv.'''
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main():
    ov = pd.read_csv(ROOT / 'results' / 'deep_overlap.csv').set_index('category_v2')
    cr = pd.read_csv(ROOT / 'results' / 'deep_crossover.csv').iloc[0]

    fig, (ax, ax2) = new_fig(h=3.4, ncols=2, gridspec_kw={'width_ratios': [1.4, 1], 'wspace': 0.75})
    rows = [('AI sentience', ov.loc['ai_sentience', 'also_general_ai'], HIGHLIGHT, 'also post in general AI'),
            ('AI partners', ov.loc['ai_partners', 'also_general_ai'], GREY, 'also post in general AI'),
            ('Mental health', ov.loc['mental_health', 'also_general_ai'], GREY, 'also post in general AI'),
            ('General AI*', ov.loc['general_ai', 'also_any_other'], GREY, 'post in any other community')]
    for i, (name, v, col, note) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, v * 100, height=0.6, color=col)
        ax.text(v * 100 + 1.5, y, f'{v * 100:.0f}%', va='center', fontsize=8.5, fontweight='bold', color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=8.3)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40, 60], ['0%', '20%', '40%', '60%'])
    ax.grid(axis='y', visible=False)
    ax.set_title("Authors who also post in general AI", fontsize=8.5, loc='left', fontweight='bold', color=INK)

    k_s, n_s = int(cr['sentience_spiral_by_both']), int(cr['sentience_texts_by_both'])
    k_g, n_g = int(cr['general_spiral_by_both']), int(cr['general_texts_by_both'])
    for y, (lab, k, n, col) in enumerate([('in general AI', k_g, n_g, GREY), ('in AI sentience', k_s, n_s, HIGHLIGHT)]):
        lo, hi = proportion_confint(k, n, method='wilson')
        ax2.barh(y, k / n * 100, height=0.6, color=col)
        ax2.plot([lo * 100, hi * 100], [y, y], color=INK, lw=0.9)
        ax2.text(hi * 100 + 1.2, y, f'{k / n * 100:.0f}%', va='center', fontsize=8.5, fontweight='bold', color=INK)
        ax2.text(hi * 100 + 1.2, y - 0.3, f'{k} of {n}', va='center', fontsize=6.6, color=MUTED)
    ax2.set_yticks([0, 1], ['in general AI', 'in AI sentience'], fontsize=8.3)
    ax2.tick_params(axis='y', length=0)
    ax2.set_xlim(0, 30)
    ax2.set_xticks([0, 10, 20, 30], ['0%', '10%', '20%', '30%'])
    ax2.grid(axis='y', visible=False)
    ax2.set_title('Same people, spiral talk', fontsize=8.5, loc='left', fontweight='bold', color=INK)

    th = headline(fig, f"Half of AI-sentience members also post in general AI. They leave the spiral talk behind",
                  f"{int(cr['authors_both']):,} people write in both. {k_s / n_s * 100:.0f}% of their AI-sentience posts use "
                  f"spiral language, {k_g} of {n_g} of their general-AI posts do "
                  f"({'p < 0.001' if cr['p_fisher'] < 0.001 else 'p = ' + format(cr['p_fisher'], '.3f')}).", wrap=70)
    fig.subplots_adjust(top=th - 0.06, bottom=0.14, left=0.15, right=0.97)
    source_note(fig, '*General AI: share posting in any other community. Line: 95% Wilson interval.')
    print(save(fig, 'fig_f8_separate_rooms'))


if __name__ == '__main__':
    main()
