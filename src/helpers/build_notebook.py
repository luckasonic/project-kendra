'''builds notebooks/report.ipynb (the analysis story). the notebook reads only results/ and figures/.
run: python src/helpers/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb'''
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def fig(name):
    return code(f"display(Image(filename=str(FIG / '{name}.png'), width=760))")


cells = [
    md('# AI psychosis on Reddit: companionship, sentience and spiral talk\n'
       'Team 6 (Viktoriia Dyrda, Luka Doroshenko), CSS-2026. This notebook tells the story of the report. '
       'All heavy computation is in `src/`; here we only read `results/` and `figures/`.'),
    code("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "RES, FIG = ROOT / 'results', ROOT / 'figures'\npd.set_option('display.width', 160)"),
    md('## 1. Data and methodology\n### 1.1 Dataset'),
    code("pd.read_csv(RES / 'dataset_summary.csv').set_index('version').T"),
    code("pd.read_csv(RES / 'cleaning_log.csv')"),
    md('We removed 2,347 records by deleted authors and 505 by seven service bots, leaving 2,406,634 records. '
       'r/BeyondThePromptAI is counted as an AI-partner community. Categories are very unequal, so we compare '
       'shares and per-member rates, never raw counts (Figure 1).'),
    fig('fig_f1_dataset_map'),
    md('### 1.2 Labels and how we checked them\n'
       '1,600 texts (400 per category, cut to 600 characters) were labelled by Claude with a fixed codebook '
       '(nine 0/1 labels plus the author\'s stance). The sample takes the first 400 distinct authors from shuffled '
       'posts, so it behaves like a random sample of posts with at most one per author. A fresh, blind Claude pass '
       're-labelled 80 texts. This is a consistency check between two Claude passes, not a check against human coders.'),
    code("v = pd.read_csv(RES / 'validation.csv')\n"
         "v[v.comparison == 'self_check_A_vs_B'][['label', 'pos_in_frame', 'pos_A', 'pos_B', 'kappa', 'kappa_lo', 'kappa_hi', 'usable']].round(2)"),
    code("v[v.comparison.str.startswith('lexicon')][['label', 'kappa', 'f1', 'precision', 'recall']].round(2)"),
    fig('fig_f12_label_reliability'),
    md('Four labels pass the rule (kappa >= 0.70 and at least 10 cases): anthropomorphism, attachment, spiral, distress. '
       'Model grief (0.65) and sentience belief are below the rule and are reported as indicative only. '
       'The hw3 keyword lists never exceed kappa 0.42, so the hw3 dictionary rates measured vocabulary, not meaning.'),
    md('## 2. Key findings'),
    md('### 2.1 Spiral talk lives in one community\n'
       '**1 in 7 AI-sentience posts (15.25%) uses spiral language; none of 400 general-AI posts does.**'),
    fig('fig_f2_spiral_prevalence'),
    code("p = pd.read_csv(RES / 'prevalence.csv')\n"
         "p[(p.label == 'spiral') & (p.stratum == 'all')][['variant', 'category_v2', 'positives', 'n', 'share', 'ci_lo', 'ci_hi', 'diff_pp_baseline_all', 'diff_lo_baseline_all', 'diff_hi_baseline_all', 'diff_pp_baseline_nosing']].round(4)"),
    md('Spiral language (awakening, recursion, resonance, a shared mission with an AI) is almost absent outside '
       'r/ArtificialSentience: 2.25% in AI-partner forums and none in general AI or mental health. Nearly all of it '
       'is written sincerely (14.25% of posts when role-play and critics are excluded). The same forum also has the '
       'most critical voices: 70 of its 400 texts argue against or debunk sentience claims.\n\n'
       'Over 16 months the community lost 85% of its volume, but the spiral share did not clearly fall '
       '(16.9% in 2025 vs 9.7% in 2026, p = 0.10). We planned to claim a peak and decline; the test does not support it.'),
    fig('fig_f3_spiral_over_time'),
    md('**Evidence.** Author-cluster bootstrap (2,000 reps): +15.25 pp (95% CI 11.75-19.00) vs general AI; identical '
       'vs general AI without r/singularity. Simpson check: the gap is positive in posts, comments and every length '
       'tercile. Fisher test q < 0.001 after Benjamini-Hochberg over 108 tests. Time trend: 2025 vs 2026, '
       'diff 7.3 pp (-0.2 to 14.2), p = 0.10, not significant.'),
    md('### 2.2 Its most active core writes it\n'
       '**One in ten authors of r/ArtificialSentience writes 75% of its spiral talk, about the same as their 72% of all posts.**'),
    fig('fig_f4_concentration'),
    code("pd.read_csv(RES / 'f4_concentration.csv').round(3)"),
    md('A small core carries the community, and the spiral talk is carried in proportion: it is not more '
       'concentrated than posting in general. 96% of the core\'s spiral posts read as sincere. The phrase "AI psychosis" '
       'therefore describes the voice of an active minority in one forum, not a mass pattern.\n\n'
       '**Evidence.** Because the sample behaves like random posts, the share of spiral texts written by top-x% authors '
       'estimates the share of all spiral posts; 95% CI by bootstrap over sampled texts: top 10% 64.8-86.0%, '
       'top 1% 15.9-37.3%. Baseline: exact concentration of all 15+ word posts (72.1% and 33.0%).'),
    md('### 2.3 AI-partner forums are small, intense and dominated by few voices\n'
       '**Per member, AI-partner forums are 11-44x busier than r/artificial; their top 50 authors write 23-79% of posts.**'),
    fig('fig_f7_intensity'),
    code("pd.read_csv(RES / 'f7_intensity.csv').round(3)"),
    md('Attachment language appears in 40% of AI-partner posts and model grief in 7.75% even in an average week. '
       'These are small clubs: r/MyGirlfriendIsAI gets 578 posts per 1,000 subscribers a month, and 50 people write 79% '
       'of it. In general AI the top 50 write 5-7%.\n\n'
       '**Evidence.** Pooled ratio (sum of posts / sum of monthly subscribers), 95% CI by bootstrap over months; '
       'r/artificial 13 (11.6-14.8) vs r/BeyondThePromptAI 142 (76-259), the least intense partner forum. '
       'Mental-health subreddits excluded (keyword-selected).'),
    md('### 2.4 When GPT-4o went away, partner forums grieved\n'
       '**Grief for a lost model was 3.5x more common in the two weeks after GPT-4o news (15.5% vs 4.4% of partner posts).**'),
    fig('fig_f6_model_grief'),
    code("display(pd.read_csv(RES / 'f6_grief.csv').round(3))\npd.read_csv(RES / 'f6_test.csv').round(4)"),
    fig('fig_f5_event_study'),
    code("e = pd.read_csv(RES / 'f5_events.csv')\n"
         "e[e.category_v2.isin(['ai_partners', 'general_ai'])][['date', 'event', 'category_v2', 'ratio', 'ci_lo', 'ci_hi', 'placebo_pct', 'q_bh']].round(3)"),
    md('The content changed more clearly than the volume. Activity rose 1.61x and 1.47x (relative to general AI) after '
       'the first two GPT-4o events, larger than 96% of ordinary weeks, but not significant once all 8 events are tested '
       '(q = 0.18), and the August jump disappears without r/MyBoyfriendIsAI (0.97x). What people wrote about did change: '
       'posts mourning a model rose from 4.4% to 13.7-17.0% in each event window.\n\n'
       '**Evidence.** Grief: Fisher exact test, pooled windows vs ordinary weeks, p = 0.0005, +11.1 pp. '
       'Caveat: the model-grief label scored kappa 0.65 in the blind re-read (below our 0.70 rule): indicative. '
       'Volume: placebo distribution over 272 ordinary dates, 3-day block bootstrap, BH over 8 events, '
       'leave-one-subreddit-out. Only the three GPT-4o events were hypothesised in advance.'),
    md('## 3. Conclusions\n'
       '- **Online behaviour:** "AI psychosis" talk is not spread across AI Reddit; it sits in one small forum, written by its most active core, mostly sincerely.\n'
       '- **What stood out:** AI-partner forums behave like tight clubs; their reaction to losing GPT-4o shows in grief, more than in volume.\n'
       '- **One insight:** the loudest AI-belief and AI-attachment discourse comes from a few hundred very active people, so it should be read as the voice of small communities, not of AI users.\n'
       '- **Open:** human-coded validation; author trajectories (cut for time); other companion platforms; longer follow-up.'),
    md('## Appendix: robustness'),
    code("p[(p.label.isin(['spiral', 'attachment', 'distress', 'model_grief'])) & (p.variant == 'all')]"
         "[['label', 'stratum', 'category_v2', 'share', 'diff_pp_baseline_all', 'diff_pp_baseline_nosing']].dropna().round(3).head(40)"),
    code("q = pd.read_csv(RES / 'qvalues.csv')\nq[q.q_bh < 0.05].sort_values('q_bh').round(5)"),
]

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
out = ROOT / 'notebooks' / 'report.ipynb'
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
