'''shared figure style for the whole report: one palette, one font, 6.5 in width.

usage:
    from helpers.style import new_fig, headline, annotate_event, source_note, direct_label, save, CAT_COL
    fig, ax = new_fig()
    ax.plot(x, y, color=CAT_COL['ai_partners'])
    headline(fig, 'finding with a number', 'what is plotted, units, n, period')
    annotate_event(ax, '2025-08-07', 'gpt-5 launch, 4o pulled')
    source_note(fig, 'source: reddit data, may 2025 - aug 2026')
    save(fig, 'fig_f5_event_study')
'''
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

INK = '#1F2430'
GREY = '#B8BDC7'
MUTED = '#6B7280'
HIGHLIGHT = '#E8177F'  # hot pink: the one coloured series in every figure (2026-11-29, replaces orange)
LIGHT = '#F9C6DE'      # pale pink for ranges / ribbons behind the highlight
CAT_COL = {
    'general_ai': '#6B7A99',
    'ai_partners': HIGHLIGHT,
    'ai_sentience': HIGHLIGHT,
    'mental_health': '#2A9D8F',
}
CAT_LABEL = {
    'general_ai': 'general ai (baseline)',
    'ai_partners': 'ai partners',
    'ai_sentience': 'ai sentience',
    'mental_health': 'mental health',
}
FIG_DIR = Path(__file__).resolve().parents[2] / 'figures'
FONT = 'DejaVu Sans'  # change once here if you want another family installed locally


def apply_style():
    mpl.rcParams.update({
        'font.family': FONT,
        'font.size': 8.5,
        'text.color': INK,
        'axes.labelcolor': INK,
        'axes.edgecolor': GREY,
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'grid.color': '#E6E8EC',
        'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.frameon': False,
        'figure.dpi': 110,
        'savefig.dpi': 300,
        'pdf.fonttype': 42,
    })


def new_fig(w=6.5, h=4.0, **kwargs):
    '''figure at real text width (6.5 in) so font sizes in the pdf are real.'''
    apply_style()
    fig, ax = plt.subplots(figsize=(w, h), **kwargs)
    return fig, ax


def headline(fig, title, subtitle=None, wrap=60):
    '''left-aligned bold title that states the finding, grey subtitle with units / n / period.'''
    lines = textwrap.wrap(title, wrap)
    y = 0.985
    for ln in lines:
        fig.text(0.01, y, ln, ha='left', va='top', fontsize=11.5, fontweight='bold', color=INK)
        y -= 0.048
    if subtitle:
        for ln in textwrap.wrap(subtitle, 105):
            fig.text(0.01, y - 0.004, ln, ha='left', va='top', fontsize=8.5, color=MUTED)
            y -= 0.036
    top = y - 0.035
    fig.subplots_adjust(top=top, bottom=0.14, left=0.09, right=0.97)
    return top


def annotate_event(ax, date, text, level=0, color=INK):
    '''thin dotted vertical line with short text directly on the chart (level staggers the heights).'''
    x = pd.Timestamp(date)
    ax.axvline(x, color=color, lw=0.8, ls=':', zorder=1)
    ax.text(x, 0.98 - 0.075 * level, ' ' + text, transform=ax.get_xaxis_transform(),
            ha='left', va='top', fontsize=7.2, color=color)


def direct_label(ax, x, y, text, color=INK, dx=0.0, dy=0.0, ha='left', **kw):
    '''label a line or dot directly instead of using a legend.'''
    if isinstance(x, pd.Timestamp):
        x = x + pd.Timedelta(days=dx)  # dx in days for date axes
    else:
        x = x + dx
    ax.text(x, y + dy, text, color=color, ha=ha, va='center', fontsize=8, fontweight='bold', clip_on=False, **kw)


def source_note(fig, text):
    fig.text(0.01, 0.012, text, ha='left', va='bottom', fontsize=7, color=MUTED)


def save(fig, name):
    '''save pdf and png (300 dpi) into figures/.'''
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f'{name}.pdf')
    fig.savefig(FIG_DIR / f'{name}.png')
    plt.close(fig)
    return FIG_DIR / f'{name}.png'


if __name__ == '__main__':
    import numpy as np
    d = pd.date_range('2025-07-01', '2026-03-01', freq='D')
    rng = np.random.default_rng(42)
    base = 100 + rng.normal(0, 6, len(d))
    spike = base.copy()
    spike[(d >= '2025-08-07') & (d < '2025-08-14')] += 140
    fig, ax = new_fig()
    ax.plot(d, base, color=GREY, lw=1)
    ax.plot(d, spike, color=CAT_COL['ai_partners'], lw=1.8)
    direct_label(ax, d[-1], spike[-1], ' ai partners', CAT_COL['ai_partners'])
    annotate_event(ax, '2025-08-07', 'gpt-5 launch, 4o pulled')
    ax.set_ylabel('activity index (pre-event level = 100)')
    ax.set_xlabel('date')
    headline(fig, 'dummy figure: a one-week spike after the event shows how the style looks',
             'daily records, index; fake data for testing the style module')
    fig.subplots_adjust(right=0.86)  # leave room for the direct label
    source_note(fig, 'source: dummy data')
    print(save(fig, 'fig_dummy_style_test'))
