'''f5: gpt-4o event study. left: daily activity (7-day average, index: median day = 100), ai partners pink,
general ai grey, jul 2025 - mar 2026, three gpt-4o events numbered. right: the three event ratios (partners vs
general ai) against the range of ordinary weeks (placebo 2.5-97.5 percentile).
reads results/f5_*.csv (written by src/event_study.py).'''
import sys
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NUM = {'GPT-5; 4o pulled': '1', '4o retirement announced': '2', '4o retired': '3'}
SHORT = {'GPT-5; 4o pulled': '4o pulled (Aug)', '4o retirement announced': 'retirement news (Jan)',
         '4o retired': '4o retired (Feb)'}


def badge(ax, x, y, text, transform=None):
    kw = dict(fontsize=7.5, color='white', ha='center', va='center', fontweight='bold',
              bbox=dict(boxstyle='circle,pad=0.25', fc=INK, ec='none'))
    if transform is not None:
        kw['transform'] = transform
    ax.text(x, y, text, **kw)


def main():
    d = pd.read_csv(ROOT / 'results' / 'f5_daily.csv', parse_dates=['day']).set_index('day')
    ev = pd.read_csv(ROOT / 'results' / 'f5_events.csv', parse_dates=['date'])
    pl = pd.read_csv(ROOT / 'results' / 'f5_placebo_summary.csv').set_index('category_v2')
    loo = pd.read_csv(ROOT / 'results' / 'f5_loo.csv')
    e = ev[(ev['category_v2'] == 'ai_partners') & ev['hypothesis'].str.startswith('confirmatory')].reset_index(drop=True)

    sm = d.rolling(7, center=True).mean()
    idx = sm / sm.median() * 100
    win = idx.loc['2025-07-01':'2026-03-15']

    fig, (ax, ax2) = new_fig(h=3.8, ncols=2, gridspec_kw={'width_ratios': [2.0, 1], 'wspace': 0.75})
    ax.plot(win.index, win['general_ai'], color=GREY, lw=1.2)
    ax.plot(win.index, win['ai_partners'], color=HIGHLIGHT, lw=2)
    ax.text(pd.Timestamp('2025-10-01'), 235, 'AI partners', color=HIGHLIGHT, fontsize=8.5, fontweight='bold')
    ax.text(pd.Timestamp('2025-10-01'), 40, 'general AI', color=MUTED, fontsize=8.5, fontweight='bold')
    ymax = win[['ai_partners', 'general_ai']].max().max()
    for _, r in e.iterrows():
        ax.axvline(r['date'], color=INK, lw=0.7, ls=':')
        badge(ax, r['date'], ymax * 1.06, NUM[r['event']])
    ax.set_ylim(0, ymax * 1.13)
    ax.set_ylabel('daily posts (typical day = 100)')
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[7, 9, 11, 1, 3]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
    ax.set_title('Daily activity, 7-day average', fontsize=8.5, loc='left', fontweight='bold', color=INK)

    p = pl.loc['ai_partners']
    ax2.axvspan(p['p2_5'], p['p97_5'], color='#ECEEF1', zorder=0)
    ax2.axvline(1, color=MUTED, lw=0.8)
    for i, r in e.iterrows():
        y = len(e) - 1 - i
        ax2.plot([r['ci_lo'], r['ci_hi']], [y, y], color=HIGHLIGHT, lw=1.2, alpha=0.6)
        ax2.scatter(r['ratio'], y, s=55, color=HIGHLIGHT, zorder=3, linewidth=0)
        ax2.text(r['ci_hi'] + 0.05, y, f"{r['ratio']:.1f}x", va='center', fontsize=8, color=INK, fontweight='bold')
    ax2.set_yticks(range(len(e)), [f"{NUM[x]}  {SHORT[x]}" for x in e['event'][::-1]], fontsize=7.2)
    ax2.tick_params(axis='y', length=0)
    ax2.set_xlim(0.4, 2.6)
    ax2.set_ylim(-0.7, len(e) - 0.4)
    ax2.set_xlabel('week after vs before\n(relative to general AI)', fontsize=7.4)
    ax2.text((p['p2_5'] + p['p97_5']) / 2, -0.62, 'grey = 95% of ordinary weeks', ha='center', va='bottom',
             fontsize=6.4, color=MUTED)
    ax2.grid(axis='y', visible=False)
    ax2.set_title('The jump', fontsize=8.5, loc='left', fontweight='bold', color=INK)

    up = e[e['ratio'] > 1]
    pct = up['placebo_pct'].min()
    q = up['q_bh'].min()
    no_mb = loo[(loo['dropped'] == 'MyBoyfriendIsAI') & (loo['event'] == 'GPT-5; 4o pulled')]['ratio'].iloc[0]
    th = headline(fig, f"AI-partner forums jumped ~{up['ratio'].mean():.1f}x after GPT-4o news",
                  f"Bigger than {pct:.0f}% of ordinary weeks, but not significant after testing 8 events "
                  f"(q = {q:.2f}). Without r/MyBoyfriendIsAI, jump 1 is {no_mb:.1f}x.", wrap=70)
    fig.subplots_adjust(top=th - 0.06, bottom=0.18, left=0.09, right=0.97)
    source_note(fig, 'Jump 3 looks low because its "before" weeks already follow event 2. Source: Reddit.')
    print(save(fig, 'fig_f5_event_study'))


if __name__ == '__main__':
    main()
