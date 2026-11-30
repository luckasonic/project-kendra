'''f12: how reliable are the labels? agreement (cohen's kappa) of a blind second claude read (80 texts) and of the
hw3 keyword lists (1,600 texts) with the main labels. reads results/validation.csv.
note: a consistency check between two claude passes, NOT a human validation.'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merge_labels import LABELS  # noqa: E402
from helpers.style import GREY, HIGHLIGHT, INK, LIGHT, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NICE = {'anthropomorphism': 'Human-like AI', 'attachment': 'Attachment', 'spiral': 'Spiral talk',
        'distress': 'Distress', 'model_grief': 'Model grief', 'sentience_belief': 'Belief AI is conscious',
        'isolation': 'Isolation', 'dependence': 'Dependence', 'conspiracy': 'Conspiracy'}
PASS = 0.70


def main():
    v = pd.read_csv(ROOT / 'results' / 'validation.csv')
    sc = v[v['comparison'] == 'self_check_A_vs_B'].set_index('label')
    lex = v[v['comparison'].str.startswith('lexicon')].set_index('label')
    kap = sc['kappa'].reindex(LABELS)
    order = sorted(LABELS, key=lambda k: (-(kap[k] if not np.isnan(kap[k]) else -9), -sc.at[k, 'pos_in_frame']))

    fig, ax = new_fig(h=4.0)
    for i, k in enumerate(order):
        y = len(order) - 1 - i
        kb, kl = kap[k], (lex.at[k, 'kappa'] if k in lex.index else np.nan)
        if not np.isnan(kb):
            ax.plot([sc.at[k, 'kappa_lo'], sc.at[k, 'kappa_hi']], [y, y], color=LIGHT, lw=5,
                    solid_capstyle='round', zorder=1)
            ax.scatter(kb, y, s=60, color=HIGHLIGHT, zorder=3, linewidth=0)
        if not np.isnan(kl):
            ax.scatter(kl, y, s=45, color=GREY, zorder=2, linewidth=0)
        n_check = int(sc.at[k, 'pos_A'])
        note = f"{int(sc.at[k, 'pos_in_frame'])} found"
        note += '; not tested' if np.isnan(kb) else f'; {n_check} in re-read'
        ax.text(1.03, y, note, va='center', fontsize=7, color=MUTED, transform=ax.get_yaxis_transform())

    ax.axvspan(PASS, 1.05, color='#F4F5F7', zorder=0)
    ax.text(PASS + 0.01, len(order) - 0.45, 'pass mark', fontsize=7.2, color=INK, va='bottom')
    top_i = len(order) - 1
    ax.annotate('second read', xy=(kap[order[0]], top_i), xytext=(kap[order[0]] - 0.04, top_i), fontsize=7.5,
                color=HIGHLIGHT, fontweight='bold', ha='right', va='center')
    kl0 = lex.at[order[0], 'kappa']
    ax.text(kl0, top_i + 0.32, 'keyword list', fontsize=7.5, color=MUTED, fontweight='bold', ha='center')
    ax.set_yticks(range(len(order)), [NICE[k] for k in order[::-1]], fontsize=8.3)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0\nchance', '0.25', '0.5', '0.75', '1\nperfect'])
    ax.set_xlabel("agreement with our labels (Cohen's kappa)")
    ax.grid(axis='x', color='#E6E8EC', lw=0.6)
    ax.grid(axis='y', visible=False)

    n_pass = int((sc['usable'] == 'yes').sum())
    n_lex = int((lex['kappa'] >= PASS).sum())
    lex_word = 'none' if n_lex == 0 else str(n_lex)
    top = headline(fig, f'A blind re-read backs {n_pass} of {len(LABELS)} labels. Old keyword lists: {lex_word}',
                   'Pink: second Claude read of 80 posts (band = 95% range). Grey: hw3 keyword lists on 1,600 posts.',
                   wrap=70)
    fig.subplots_adjust(left=0.2, right=0.75, bottom=0.19, top=top - 0.03)
    source_note(fig, 'A consistency check between two Claude reads, not a check by human coders. Source: Reddit, May 2025 - Aug 2026.')
    print(save(fig, 'fig_f12_label_reliability'))


if __name__ == '__main__':
    main()
