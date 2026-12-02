'''f9: community fingerprint. left: share of labelled posts per community with each label (cell shade = share,
one pink hue). right: stance composition per community. reads results/deep_fingerprint.csv.'''
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CATS = ['general_ai', 'ai_partners', 'ai_sentience', 'mental_health']
CNAME = ['General\nAI', 'AI\npartners', 'AI\nsentience', 'Mental\nhealth']
ROWS = [('spiral', 'Spiral talk'), ('sentience_belief', 'Belief AI is conscious*'), ('anthropomorphism', 'Human-like AI'),
        ('attachment', 'Attachment to AI'), ('model_grief', 'Grief for a model*'), ('distress', 'Own distress')]
STANCE = [('stance_sincere', 'sincere', HIGHLIGHT), ('stance_critical_or_debunking', 'critical', '#4B5263'),
          ('stance_roleplay_or_jargon', 'role-play', '#8A90A0'), ('stance_quoting_or_reporting', 'quoting', GREY),
          ('stance_not_applicable', 'neutral', '#E4E6EA')]


def main():
    fp = pd.read_csv(ROOT / 'results' / 'deep_fingerprint.csv').set_index('category_v2').loc[CATS]
    cmap = mcolors.LinearSegmentedColormap.from_list('pink', ['#FFFFFF', HIGHLIGHT])
    fig, (ax, ax2) = new_fig(h=3.9, ncols=2, gridspec_kw={'width_ratios': [1.55, 1], 'wspace': 0.55})

    m = np.array([[fp.loc[c, k] for c in CATS] for k, _ in ROWS])
    ax.imshow(m, cmap=cmap, vmin=0, vmax=0.45, aspect='auto')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j] * 100
            ax.text(j, i, f'{v:.0f}%' if v >= 1 else ('<1%' if v > 0 else '0'), ha='center', va='center', fontsize=8.5,
                    color='white' if v > 25 else (INK if v >= 1 else MUTED), fontweight='bold' if v >= 10 else 'normal')
    ax.set_xticks(range(4), CNAME, fontsize=7.8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS], fontsize=8)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ROWS), 1), minor=True)
    ax.grid(which='minor', color='white', lw=2)
    ax.tick_params(which='minor', length=0)

    for j, c in enumerate(CATS[::-1]):
        left = 0
        for col, name, colour in STANCE:
            v = fp.loc[c, col] * 100
            ax2.barh(j, v, left=left, color=colour, height=0.62, edgecolor='white', linewidth=1)
            if v >= 9 and name in ('sincere', 'critical'):
                ax2.text(left + v / 2, j, f'{v:.0f}%', ha='center', va='center', fontsize=7.5, color='white',
                         fontweight='bold')
            left += v
    ax2.set_yticks(range(4), [n.replace('\n', ' ') for n in CNAME[::-1]], fontsize=7.8)
    ax2.tick_params(length=0)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([])
    ax2.spines['bottom'].set_visible(False)
    ax2.grid(False)
    ax2.spines['left'].set_visible(False)
    ax2.set_ylim(-1.3, 3.5)
    ax2.set_title('How they speak', fontsize=8.5, loc='left', fontweight='bold', color=INK)
    for i, (col, name, colour) in enumerate(STANCE[:4]):
        ax2.text((i % 2) * 50, -0.75 - (i // 2) * 0.35, '■ ' + name, color=colour if colour != GREY else MUTED,
                 fontsize=6.8, va='center')

    sp = fp.loc['ai_sentience', 'stance_critical_or_debunking'] * 100
    th = headline(fig, 'Each community has its own language. General AI speaks almost none of them',
                  f"Share of {int(fp['n'].min()):,} labelled posts per community. AI sentience is also the most contested community: "
                  f"{sp:.0f}% of its posts argue against the claims.", wrap=70)
    fig.subplots_adjust(top=th - 0.1, bottom=0.17, left=0.2, right=0.98)
    source_note(fig, '*Label below our agreement rule (see Methods): indicative only.')
    print(save(fig, 'fig_f9_fingerprint'))


if __name__ == '__main__':
    main()
