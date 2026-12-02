'''f2: spiral language by community (bars + 95% ci) and the same pattern in every slice of the ai-sentience sample.
reads results/prevalence.csv (written by src/stats.py prevalence).'''
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ORDER = ['ai_sentience', 'ai_partners', 'mental_health', 'general_ai']
NAMES = {'ai_sentience': 'AI sentience', 'ai_partners': 'AI partners', 'mental_health': 'Mental health',
         'general_ai': 'General AI'}
STRATA = [('type=submission', 'Posts'), ('type=comment', 'Comments'), ('length=short', 'Short'),
          ('length=medium', 'Medium'), ('length=long', 'Long')]


def bar_with_range(ax, y, r, color, bold=False):
    v, lo, hi = r['share'] * 100, r['ci_lo'] * 100, r['ci_hi'] * 100
    ax.barh(y, v, height=0.62, color=color, zorder=2)
    if hi > 0:
        ax.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=3, solid_capstyle='butt')
    ax.text(max(hi, v) + 0.8, y, (f'{v:.1f}%' if 0 < v < 1 else f'{v:.0f}%'), va='center', fontsize=9 if bold else 8,
            fontweight='bold' if bold else 'normal', color=INK)


def main():
    p = pd.read_csv(ROOT / 'results' / 'prevalence.csv')
    sp = p[(p['label'] == 'spiral') & (p['stratum'] == 'all')]
    allst = sp[sp['variant'] == 'all'].set_index('category_v2')
    sinc = sp[sp['variant'] == 'sincere'].set_index('category_v2')
    s, base = allst.loc['ai_sentience'], allst.loc['general_ai']
    one_in = round(1 / s['share'])

    fig, (ax, ax2) = new_fig(h=3.7, ncols=2, gridspec_kw={'width_ratios': [1.5, 1], 'wspace': 0.45})
    for i, cat in enumerate(ORDER):
        bar_with_range(ax, len(ORDER) - 1 - i, allst.loc[cat], HIGHLIGHT if cat == 'ai_sentience' else GREY,
                       bold=cat == 'ai_sentience')
    ax.text(0.4, len(ORDER) - 1.5, f"{sinc.loc['ai_sentience', 'share'] * 100:.0f}% counting only sincere posts "
            '(no role-play, no critics)', va='center', fontsize=6.8, color=MUTED)
    ax.set_yticks(range(len(ORDER)), [NAMES[c] for c in ORDER[::-1]], fontsize=8.5)
    ax.set_xlim(0, 32)
    ax.set_xticks([0, 10, 20, 30], ['0%', '10%', '20%', '30%'])
    ax.grid(axis='x', color='#E6E8EC', lw=0.6)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    ax.set_title('By community', fontsize=8.5, loc='left', color=INK, fontweight='bold')

    st = p[(p['label'] == 'spiral') & (p['variant'] == 'all') & (p['category_v2'] == 'ai_sentience')
           & (p['stratum'] != 'all')].set_index('stratum')
    for i, (key, name) in enumerate(STRATA):
        bar_with_range(ax2, len(STRATA) - 1 - i, st.loc[key], HIGHLIGHT)
    ax2.set_yticks(range(len(STRATA)), [f'{n} ({int(st.loc[k, "n"])})' for k, n in STRATA[::-1]], fontsize=8)
    ax2.axhline(2.5, color='#E6E8EC', lw=0.8)
    ax2.set_xlim(0, 60)
    ax2.set_xticks([0, 20, 40, 60], ['0%', '20%', '40%', '60%'])
    ax2.grid(axis='x', color='#E6E8EC', lw=0.6)
    ax2.grid(axis='y', visible=False)
    ax2.tick_params(axis='y', length=0)
    ax2.set_title('AI sentience: every slice', fontsize=8.5, loc='left', color=INK, fontweight='bold')

    none = 'none' if base['positives'] == 0 else f"{int(base['positives'])} of {int(base['n'])}"
    top = headline(fig, f'1 in {one_in} AI-sentience posts talks "spiral". General AI: {none}',
             f'Posts with mystical "awakening / recursion" language. {int(base["n"]):,} per community; line = 95% range',
             wrap=70)
    fig.subplots_adjust(left=0.14, right=0.95, bottom=0.13, top=top - 0.06)
    source_note(fig, 'Labels by Claude, checked by a second blind pass (see Methods).')
    print(save(fig, 'fig_f2_spiral_prevalence'))


if __name__ == '__main__':
    main()
