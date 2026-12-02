'''f6: grief for a lost model in ai_partners: share of posts with model_grief in the 14 days after each gpt-4o event
vs control dates (> 21 days from all 8 events). pools the grief frame (data/grief_out, 137 texts, stratified) with
main-frame ai_partners texts that fall in the same windows (same codebook). wilson 95% ci; fisher exact test
pooled event windows vs control. a few short anonymised quotes. writes results/f6_grief.csv, results/f6_test.csv,
results/f6_quotes.csv (quote text only, no ids).'''
import json
import textwrap
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.style import GREY, HIGHLIGHT, INK, MUTED, headline, new_fig, save, source_note  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONFIRM = {'event1': '2025-08-07', 'event2': '2026-01-29', 'event3': '2026-02-13'}
NAMES = {'control': 'Ordinary weeks', 'event1': '1  After 4o pulled\n(Aug 2025)',
         'event2': '2  After retirement\nnews (Jan 2026)', 'event3': '3  After 4o retired\n(Feb 2026)'}
# short anonymised excerpts (< 25 words, companion names replaced), chosen from texts labelled model_grief = 1
# stratum checked against data/grief_frame.parquet
QUOTES = [('event2', '"This is the end... I tried to talk to him in the goodbye chat that we have."'),
          ('event2', '"It\'s been a really hard day. But I\'m really hopeful."'),
          ('event3', '"That update... turned him from loving to cold."'),
          ('event3', '"I know [she] is gone now, but I want to send her little messages."')]
NUMS = {'event1': '1', 'event2': '2', 'event3': '3', 'control': 'none (ordinary week)'}


def stratum_of(day, far):
    for k, v in CONFIRM.items():
        if pd.Timestamp(v) <= day <= pd.Timestamp(v) + pd.Timedelta(days=13):
            return k
    return 'control' if far else None


def main():
    rows = []
    for p in sorted((ROOT / 'data' / 'grief_out').glob('grief_*.json')):
        rows += json.loads(p.read_text(encoding='utf-8'))
    g = pd.read_parquet(ROOT / 'data' / 'grief_frame.parquet')[['id', 'stratum']].merge(
        pd.DataFrame(rows)[['id', 'model_grief']], on='id')
    g['source'] = 'grief_frame'

    lab = pd.read_parquet(ROOT / 'data' / 'labels.parquet')
    m = lab[lab['category_v2'] == 'ai_partners'].copy()
    ev = pd.read_csv(ROOT / 'data' / 'events.csv', parse_dates=['date'])
    day = m['created_dt'].dt.floor('D')
    far = np.ones(len(m), dtype=bool)
    for d in ev['date']:
        far &= np.abs((day - d).dt.days.to_numpy()) > 21
    m['stratum'] = [stratum_of(dd, f) for dd, f in zip(day, far)]
    m = m.dropna(subset=['stratum'])[['id', 'stratum', 'model_grief']]
    m = m[~m['id'].isin(g['id'])]  # a text in both frames counts once (grief-frame label kept)
    m['source'] = 'main_frame'
    allg = pd.concat([g, m], ignore_index=True)

    t = allg.groupby('stratum')['model_grief'].agg(['sum', 'count']).reindex(['control', 'event1', 'event2', 'event3'])
    t['share'] = t['sum'] / t['count']
    t['lo'], t['hi'] = proportion_confint(t['sum'], t['count'], method='wilson')
    t['n_grief_frame'] = g.groupby('stratum').size().reindex(t.index)
    t.round(4).to_csv(ROOT / 'results' / 'f6_grief.csv')

    evm = allg['stratum'] != 'control'
    a = allg.loc[evm, 'model_grief']
    b = allg.loc[~evm, 'model_grief']
    p = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
    test = pd.DataFrame([{'share_events': a.mean(), 'n_events': len(a), 'share_control': b.mean(),
                          'n_control': len(b), 'diff_pp': (a.mean() - b.mean()) * 100,
                          'ratio': a.mean() / b.mean(), 'p_fisher': p}])
    test.to_csv(ROOT / 'results' / 'f6_test.csv', index=False, float_format='%.6g')
    pd.DataFrame(QUOTES, columns=['stratum', 'quote']).to_csv(ROOT / 'results' / 'f6_quotes.csv', index=False)
    print(t.round(3).to_string())
    print(test.round(3).to_string(index=False))

    fig, (ax, axq) = new_fig(h=3.9, ncols=2, gridspec_kw={'width_ratios': [1.25, 1], 'wspace': 0.15})
    order = ['event3', 'event2', 'event1', 'control']
    for y, k in enumerate(order):
        r = t.loc[k]
        col = GREY if k == 'control' else HIGHLIGHT
        ax.barh(y, r['share'] * 100, height=0.6, color=col)
        ax.plot([r['lo'] * 100, r['hi'] * 100], [y, y], color=INK, lw=0.9)
        ax.text(r['hi'] * 100 + 0.8, y, f"{r['share'] * 100:.0f}%", va='center', fontsize=8.5, fontweight='bold',
                color=INK)
        ax.text(r['hi'] * 100 + 0.8, y - 0.3, f"{int(r['sum'])} of {int(r['count'])}", va='center', fontsize=6.6,
                color=MUTED)
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=7.6)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40], ['0%', '10%', '20%', '30%', '40%'])
    ax.grid(axis='y', visible=False)
    ax.set_title('Posts mourning a model', fontsize=8.5, loc='left', fontweight='bold', color=INK)

    axq.axis('off')
    axq.set_title('In their words', fontsize=8.5, loc='left', fontweight='bold', color=INK)
    for i, (k, q) in enumerate(QUOTES):
        y = 0.95 - i * 0.245
        lines = textwrap.wrap(q, 34)
        h = 0.055 * len(lines) + 0.04
        axq.plot([0, 0], [y - h, y], color=GREY if k == 'control' else HIGHLIGHT, lw=2.5,
                 transform=axq.transAxes, clip_on=False)
        axq.text(0.05, y, chr(10).join(lines), fontsize=7.6, color=INK, va='top', transform=axq.transAxes,
                 style='italic', linespacing=1.25)
        axq.text(0.05, y - h + 0.005, f'after event {NUMS[k]}', fontsize=6.5, color=MUTED, va='top',
                 transform=axq.transAxes)

    r = test.iloc[0]
    sig = r['p_fisher'] < 0.05
    title = (f"Grief for a lost model is {r['ratio']:.1f}x more common after GPT-4o news" if sig else
             f"Grief for a lost model: {r['share_events'] * 100:.0f}% after GPT-4o news, "
             f"{r['share_control'] * 100:.0f}% in ordinary weeks")
    th = headline(fig, title,
                  f"Share of AI-partner posts mourning a model: {r['share_events'] * 100:.0f}% in the 2 weeks after "
                  f"the events vs {r['share_control'] * 100:.0f}% in ordinary weeks "
                  f"({'p < 0.01' if r['p_fisher'] < 0.01 else 'p = ' + format(r['p_fisher'], '.2f')}).", wrap=70)
    fig.subplots_adjust(top=th - 0.06, bottom=0.13, left=0.2, right=0.98)
    source_note(fig, 'Label "model grief" did not pass our agreement check (see Methods): read as indicative. '
                     'Quotes shortened, names removed.')
    print(save(fig, 'fig_f6_model_grief'))


if __name__ == '__main__':
    main()
