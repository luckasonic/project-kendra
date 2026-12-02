'''f3: spiral talk over time in ai_sentience. top: share of labelled texts with spiral language, pooled over
3 months (centred) with wilson 95% band, raw months as faint dots; bottom: monthly volume of the community.
also tests 2025 vs 2026 share (fisher exact, bootstrap ci over texts = authors, one text per author).
writes results/f3_spiral_monthly.csv and results/f3_trend_test.csv.'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, LIGHT, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
EVENTS = ['2025-08-07', '2026-02-13']


def main():
    lab = pd.read_parquet(ROOT / 'data' / 'labels.parquet')
    s = lab[lab['category_v2'] == 'ai_sentience'].copy()
    s['month'] = s['created_dt'].dt.to_period('M')
    m = s.groupby('month')['spiral'].agg(['sum', 'count'])
    m = m.reindex(pd.period_range('2025-05', '2026-08', freq='M'), fill_value=0)
    roll = m.rolling(3, center=True, min_periods=2).sum()
    m['share'] = m['sum'] / m['count'].replace(0, np.nan)
    m['share_3m'] = roll['sum'] / roll['count']
    lo, hi = proportion_confint(roll['sum'], roll['count'], method='wilson')
    m['lo_3m'], m['hi_3m'] = lo, hi

    vol = pd.read_parquet(ROOT / 'data' / 'clean.parquet', columns=['category_v2', 'created_dt'])
    vol = vol[vol['category_v2'] == 'ai_sentience']['created_dt'].dt.to_period('M').value_counts().sort_index()
    m['volume'] = vol.reindex(m.index).fillna(0).astype(int)
    m.index.name = 'month'
    m.round(4).to_csv(ROOT / 'results' / 'f3_spiral_monthly.csv')

    # test: 2025 vs 2026
    s['year'] = s['created_dt'].dt.year
    a = s[s['year'] == 2025]['spiral'].to_numpy()
    b = s[s['year'] == 2026]['spiral'].to_numpy()
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
    p = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
    test = pd.DataFrame([{'share_2025': a.mean(), 'n_2025': len(a), 'share_2026': b.mean(), 'n_2026': len(b),
                          'diff_pp': (a.mean() - b.mean()) * 100, 'diff_lo_pp': np.percentile(boots, 2.5) * 100,
                          'diff_hi_pp': np.percentile(boots, 97.5) * 100, 'p_fisher': p}])
    test.to_csv(ROOT / 'results' / 'f3_trend_test.csv', index=False, float_format='%.6g')
    print(m.round(3).to_string())
    print(test.round(3).to_string(index=False))

    x = m.index.to_timestamp() + pd.Timedelta(days=14)
    fig, (ax, axv) = new_fig(h=4.4, nrows=2, sharex=True, gridspec_kw={'height_ratios': [2.6, 1], 'hspace': 0.12})
    ax.fill_between(x, m['lo_3m'] * 100, m['hi_3m'] * 100, color=LIGHT, lw=0, zorder=1)
    ax.plot(x, m['share_3m'] * 100, color=HIGHLIGHT, lw=2.2, zorder=3)
    ok = m['count'] > 0
    ax.scatter(x[ok], m.loc[ok, 'share'] * 100, s=np.clip(m.loc[ok, 'count'], 4, 80) * 0.6, color=HIGHLIGHT,
               alpha=0.25, linewidth=0, zorder=2)
    ax.set_ylim(0, 45)
    ax.set_yticks([0, 10, 20, 30, 40], ['0%', '10%', '20%', '30%', '40%'])
    ax.set_ylabel('posts with spiral talk')
    lo_s, hi_s = m['share_3m'].min() * 100, m['share_3m'].max() * 100
    ax.text(x[6], 34, f'3-month share: {lo_s:.0f}% to {hi_s:.0f}%', ha='center', va='bottom', fontsize=8,
            fontweight='bold', color=HIGHLIGHT)

    ev = pd.read_csv(ROOT / 'data' / 'events.csv').set_index('date')
    for d in EVENTS:
        for a_ in (ax, axv):
            a_.axvline(pd.Timestamp(d), color=INK, lw=0.7, ls=':', zorder=0)
        ax.text(pd.Timestamp(d), 44, ' ' + ev.loc[d, 'short'], fontsize=7, color=INK, va='top', ha='left')

    axv.bar(x, m['volume'] / 1000, width=22, color=GREY, zorder=2)
    axv.set_ylabel('posts per\nmonth (k)', fontsize=7.5)
    vmax_i = m['volume'].idxmax()
    last3 = m['volume'].iloc[-3:].mean()
    shrink = 1 - last3 / m.loc[vmax_i, 'volume']
    axv.text(x[m.index.get_loc(vmax_i)], m.loc[vmax_i, 'volume'] / 1000, f" {m.loc[vmax_i, 'volume'] / 1000:.0f}k",
             fontsize=7.5, va='bottom', ha='left', color=INK)
    axv.text(x[-1], last3 / 1000 + 2, f'{last3 / 1000:.0f}k', fontsize=7.5, va='bottom', ha='center', color=INK)
    axv.grid(axis='y', color='#E6E8EC', lw=0.6)
    axv.xaxis.set_major_formatter(__import__('matplotlib.dates', fromlist=['DateFormatter']).DateFormatter('%b\n%Y'))
    axv.xaxis.set_major_locator(__import__('matplotlib.dates', fromlist=['MonthLocator']).MonthLocator(bymonth=[1, 4, 7, 10]))

    t = test.iloc[0]
    clear = t['p_fisher'] < 0.05
    pd.DataFrame([{'peak_month': str(vmax_i), 'peak_volume': int(m.loc[vmax_i, 'volume']),
                   'last3_mean_volume': round(last3), 'shrink_share': round(shrink, 4),
                   'share_3m_min': round(lo_s / 100, 4), 'share_3m_max': round(hi_s / 100, 4)}]).to_csv(
        ROOT / 'results' / 'f3_volume_shrink.csv', index=False)
    if clear:
        title = (f"The crowd shrank by {shrink * 100:.0f}%. Spiral talk fell less: "
                 f"{t['share_2025'] * 100:.0f}% to {t['share_2026'] * 100:.0f}% of posts")
        note = f"significant, p = {t['p_fisher']:.3f}"
    else:
        title = f'The crowd shrank by {shrink * 100:.0f}%. The spiral talk stayed'
        note = 'change not significant'
    th = headline(fig, title,
                  f"Top: share of AI-sentience posts with spiral language ({t['share_2025'] * 100:.0f}% in 2025, "
                  f"{t['share_2026'] * 100:.0f}% in 2026, {note}). Bottom: posts per month.",
                  wrap=70)
    fig.subplots_adjust(top=th - 0.02, bottom=0.12, left=0.11, right=0.97)
    source_note(fig, f"Line: 3-month average, band: 95% range, dots: single months. {int(m['count'].sum())} labelled "
                     'posts from r/ArtificialSentience, one per author.')
    print(save(fig, 'fig_f3_spiral_over_time'))


if __name__ == '__main__':
    main()
