'''figures b1-b6 from results/belief_*.csv. titles describe what is plotted: read the charts first, then rewrite
the title of any figure you use into the finding it supports.

usage: python src/figures/fig_belief.py
'''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from belief_common import CATS, NAMES, THEMES  # noqa: E402
from helpers.style import GREY, HIGHLIGHT, INK, LIGHT, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'results'
METHOD = ROOT / 'data' / 'belief_method.json'


def source_text():
    method = json.loads(METHOD.read_text()) if METHOD.exists() else {}
    definition = method.get(
        'definition',
        'Consciousness talk: a passage about an AI\'s inner life, matched by meaning.',
    )
    return ('Source: Reddit, May 2025 - Aug 2026, bots removed.\n'
            + definition + '\n' + method.get('note', 'Topic method unknown.'))

def read(name):
    p = RES / f'belief_{name}.csv'
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 2 else pd.DataFrame()


def finish(fig, name, title, sub, left=0.17, bottom=0.17, right=0.95, gap=0.02, note=None):
    top = headline(fig, title, sub, wrap=62)
    bottom += 0.22 / fig.get_figheight()  # room for the three-line source note
    fig.subplots_adjust(top=top - gap, bottom=bottom, left=left, right=right)
    source_note(fig, note or source_text())
    if fig.axes and fig.axes[0].get_subplotspec() is not None:
        fig.subplots_adjust(hspace=0.55)
    print(save(fig, name))


def pct(ax, axis='x', decimals=0):
    getattr(ax, f'{axis}axis').set_major_formatter(PercentFormatter(1, decimals=decimals))


def b1_reach():
    r = read('reach').sort_values('share_records')
    fig, axes = new_fig(h=3.4, ncols=2, sharey=True)
    for ax, col, lab in zip(axes, ['share_records', 'share_authors'], ['of posts and comments', 'of authors, at least once']):
        y = np.arange(len(r))
        if col == 'share_records':
            ax.hlines(y, r['lo'], r['hi'], color=LIGHT, lw=6)
        ax.scatter(r[col], y, color=HIGHLIGHT, s=40, zorder=3)
        for yy, v in zip(y, r[col]):
            ax.annotate(f'{v:.1%}', (v, yy), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=7.5)
        ax.set_title(lab, fontsize=8.5, loc='left')
        ax.set_xlim(0, max(r['hi'].max() if col == 'share_records' else r[col].max(), 1e-3) * 1.2)
        ax.set_ylim(-0.5, len(r) - 0.4)
        ax.grid(axis='y', visible=False)
        pct(ax)
    axes[0].set_yticks(np.arange(len(r)), [NAMES[c] for c in r['category_v2']])
    finish(fig, 'fig_b1_reach', 'How far AI-consciousness talk reaches in each community',
           'Share raising the topic. Pale bar: 95% interval (authors resampled).', gap=0.07)


def b2_monthly():
    m = read('monthly')
    cats = [c for c in CATS if c in set(m['category_v2'])]
    fig, axes = new_fig(h=5.2, nrows=len(cats), sharex=True, sharey=True, squeeze=False)
    ev = pd.read_csv(ROOT / 'data' / 'events.csv', parse_dates=['date'])
    for ax, c in zip(axes[:, 0], cats):
        x = m[m['category_v2'] == c]
        t = pd.to_datetime(x['month']) + pd.Timedelta(days=14)
        ax.plot(t, x['share'].where(x['records'] >= 200), color=HIGHLIGHT, lw=1.8)
        for day in ev['date']:
            ax.axvline(day, color=GREY, lw=0.7, ls=':')
        ax.set_title(NAMES[c], loc='left', fontsize=8.5, fontweight='bold')
        pct(ax, 'y')
    axes[-1, 0].tick_params(axis='x', rotation=0, labelsize=7)
    axes[0, 0].set_ylim(0, max(m.loc[m['records'] >= 200, 'share'].max(), 1e-3) * 1.15)
    fig.set_layout_engine('none')
    finish(fig, 'fig_b2_monthly', 'AI-consciousness talk month by month',
           'Share of each community\'s records raising the topic. Dotted lines: dates in data/events.csv. '
           'Months under 200 records hidden.', left=0.09, bottom=0.13, gap=0.05)



def b3_themes():
    t = read('themes')
    cats = [c for c in CATS if c in set(t['category_v2'])]
    order = list(THEMES)
    grid = lambda g: t[t['group'] == g].pivot(index='theme', columns='category_v2', values='share').reindex(index=order, columns=cats)
    con, oth = grid('consciousness'), grid('other')
    n = t[t['group'] == 'consciousness'].groupby('category_v2')['n'].first()
    show = con.mask(np.repeat((n.reindex(cats).to_numpy() < 20)[None, :], len(order), 0))
    fig, ax = new_fig(h=5.0)
    cmap = LinearSegmentedColormap.from_list('p', ['#FFFFFF', LIGHT, HIGHLIGHT])
    ax.imshow(show.to_numpy(float), cmap=cmap, aspect='auto', vmin=0)
    top = np.nanmax(show.to_numpy(float))
    for i in range(len(order)):
        for j in range(len(cats)):
            v = show.iat[i, j]
            if pd.notna(v):
                white = v > 0.65 * top
                ax.text(j, i - 0.1, f'{v:.0%}', ha='center', va='center', fontsize=10, fontweight='bold',
                        color='white' if white else INK)
                ax.text(j, i + 0.25, f'elsewhere {oth.iat[i, j]:.0%}', ha='center', va='center', fontsize=6.5,
                        color='white' if white else MUTED)
    ax.set_xticks(range(len(cats)), [f'{NAMES[c]}\nn={int(n.get(c, 0)):,}' for c in cats])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), order, fontsize=7.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    finish(fig, 'fig_b3_themes', 'What each community mentions when it talks about AI consciousness',
           'Large: share of consciousness records using the theme\'s words. "elsewhere": same community\'s other records. '
           'Longer texts match more words.', left=0.2, bottom=0.1, gap=0.1,
           note=source_text() + '\nThemes are unvalidated keyword lists: read examples before claiming a reason.')


def b4_concentration():
    c = read('concentration')
    c = c[np.isclose(c['top'], 0.10)].sort_values('share_cand')
    fig, ax = new_fig(h=3.4)
    y = np.arange(len(c))
    ax.hlines(y, c['share_all'], c['share_cand'], color=GREY, lw=1.5)
    ax.scatter(c['share_all'], y, color=GREY, s=45, zorder=3, label='of all records')
    ax.scatter(c['share_cand'], y, color=HIGHLIGHT, s=45, zorder=3, label='of consciousness talk')
    for yy, a, b in zip(y, c['share_all'], c['share_cand']):
        ax.annotate(f'{b:.0%} vs {a:.0%}', (max(a, b), yy), textcoords='offset points', xytext=(8, -3), fontsize=7.5)
    ax.set_yticks(y, [NAMES[k] for k in c['category_v2']])
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-0.5, len(c) - 0.2)
    ax.set_xticks([0, .25, .5, .75, 1])
    pct(ax)
    ax.grid(axis='y', visible=False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 0.98), ncols=2, fontsize=7.5)
    finish(fig, 'fig_b4_concentration', 'How much the most active 10% of authors write',
           'All records vs consciousness talk, counted on the full data (no sample).', gap=0.07)


def b5_crossover():
    x = read('crossover')
    x = x.dropna(subset=['share_a']) if 'share_a' in x else x.iloc[:0]
    if not len(x):
        print('b5 skipped: no pair of communities has enough shared authors')
        return
    fig, ax = new_fig(h=1.7 + 0.62 * len(x))
    for i, r in enumerate(x.iloc[::-1].itertuples()):
        ax.plot([r.share_a, r.share_b], [i, i], color=GREY, lw=1.5)
        for v, room, col, dy in [(r.share_a, r.room_a, INK, 9), (r.share_b, r.room_b, HIGHLIGHT, -14)]:
            ax.scatter(v, i, color=col, s=40, zorder=3)
            ax.annotate(f'in {NAMES[room]}: {v:.1%}', (v, i), textcoords='offset points', xytext=(0, dy),
                        ha='center', fontsize=7.2, color=col)
    ax.set_yticks(range(len(x)), [f'{int(n):,} authors' for n in x['authors'][::-1]])
    ax.set_ylim(-0.6, len(x) - 0.4)
    ax.margins(x=0.18)
    pct(ax, decimals=1)
    ax.grid(axis='y', visible=False)
    h = fig.get_figheight()
    finish(fig, 'fig_b5_crossover', 'Same people, different rooms',
           'Authors active in two communities (3+ records in each): average share of their own records raising AI '
           'consciousness in each.', bottom=0.85 / h)


def b6_replies():
    r = read('replies')
    if not len(r):
        print('b6 skipped: too few replies')
        return
    cols = [('reply_stays_on_topic', 'stays on the topic'), ('reply_uses_how_it_works', 'uses "how it works" words'),
            ('reply_cites_ai_words', 'cites what an AI said')]
    fig, axes = new_fig(h=3.4, ncols=3, sharey=True)
    r = r.set_index('category_v2').reindex([c for c in CATS if c in set(r['category_v2'])])[::-1]
    for ax, (col, lab) in zip(axes, cols):
        ax.barh(range(len(r)), r[col], color=HIGHLIGHT, height=0.55)
        for i, v in enumerate(r[col]):
            ax.text(v, i, f' {v:.0%}', va='center', fontsize=7.5)
        ax.set_xlim(0, max(r[col].max(), 0.01) * 1.35)
        ax.set_title(lab, fontsize=8, loc='left')
        ax.set_xticks([])
        ax.grid(False)
    axes[0].set_yticks(range(len(r)), [f'{NAMES[c]}\n{int(n):,} replies' for c, n in zip(r.index, r['replies'])], fontsize=7.5)
    finish(fig, 'fig_b6_replies', 'What comes back when someone raises AI consciousness',
           'Direct replies by other authors. Keyword matches: they do not show agreement or disagreement.', left=0.19, gap=0.07)


if __name__ == '__main__':
    for f in [b1_reach, b2_monthly, b3_themes, b4_concentration, b5_crossover, b6_replies]:
        f()
