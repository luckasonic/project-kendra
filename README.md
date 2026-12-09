# Where AI Psychosis Lives 

We study how ten Reddit communities write about AI companionship, AI sentience and "AI psychosis", using 2.4 million posts and comments from May 2025 to August 2026; the project describes language and makes no clinical claims.

Dataset: [Google Drive](https://drive.google.com/file/d/15ZBKsgG8ZSuGAr_ync5AWa2hCbzgDejo/view?usp=sharing) (built from the monthly Reddit dumps on [Academic Torrents](https://academictorrents.com)).

## Key findings

- **Spiral talk sits in one forum.** 12.7% of r/ArtificialSentience posts use mystical "spiral" language (awakening, recursion, resonance). In general AI forums it is 9 of 2,400 posts.
- **The language belongs to the community.** 9,328 people post in both r/ArtificialSentience and general AI forums. 12.3% of their AI-sentience posts use spiral language, against 1.8% (5 of 284) of their general-AI posts (p < 0.001).
- **Regular members write it.** Spiral writers post almost twice as much as other members (median 24 vs 13 posts), yet the 10% most active authors write only 56% of the spiral talk, below their 72% share of all posts.
- **AI-partner forums are small, intense clubs.** Per subscriber they are 11-44x busier than r/artificial, their 50 most active authors write 23-79% of everything, and 30% of their posts express attachment to an AI.
- **Losing GPT-4o showed up as grief.** In the two weeks after each GPT-4o event, 15.0% of partner posts mourned a lost model, against 2.5% in ordinary weeks (5.9x, p < 0.001). Posting volume rose about 1.5x, which is not significant across the eight events we tested.

![Same people, different language](figures/fig_f8_separate_rooms.png)

![Grief after GPT-4o news](figures/fig_f6_model_grief.png)

## Repo layout

```
src/                   pipeline scripts, run in the order below
  belief_*.py          AI-consciousness scan over all records (run_belief.py runs it end to end)
src/figures/           one script per figure: fig_f1.py ... fig_f12.py, fig_belief.py (b1-b6)
src/helpers/           shared code: style.py (figure style), preprocess.py (raw dumps -> csv),
                       to_parquet.py, lexicons.py, compact_to_json.py, dataset_summary.py, build_notebook.py
data/                  derived data, not in git (except events.csv)
docs/                  labelling_prompt.md: the codebook used for every label
results/               small csv files behind every number and chart
figures/               final charts, pdf + png at 300 dpi
notebooks/             eda.ipynb (exploration), report.ipynb (analysis story)
```

## Reproduce

Python 3, run from the repo root. Seed 42 everywhere.

```bash
pip install -r requirements.txt

# 1. data
python src/helpers/preprocess.py <folder with RC_/RS_ monthly csv files> -o data/ai_psychosis.csv --thread-ai-in mental_health
python src/helpers/to_parquet.py          # -> data/ai_psychosis.parquet
python src/clean.py                       # drop deleted authors and bots -> data/clean.parquet, data/sample_50k.parquet

# 2. labels (9,600 texts, 192 batches of 50)
python src/make_frame.py                  # -> data/label_batches/
#   label each batch with docs/labelling_prompt.md into data/label_out/batch_XX.txt, then:
#   python src/helpers/compact_to_json.py data/label_out/batch_XX.txt
python src/merge_labels.py                # -> data/labels.parquet, results/label_counts.csv
python src/make_selfcheck.py              # 80 texts for the blind second labelling pass

# 3. statistics
python src/stats.py validate              # label agreement -> results/validation.csv
python src/stats.py prevalence            # shares with author bootstrap -> results/prevalence.csv
python src/event_study.py                 # GPT-4o event study -> results/f5_*.csv
python src/make_grief_frame.py            # extra AI-partner texts for the grief analysis
python src/helpers/dataset_summary.py
python src/deeper.py                      # author overlap, fingerprint, reception, tenure -> results/deep_*.csv

# 4. AI-consciousness scan over all records
python src/belief_keyword_baseline.py     # keyword version -> results/belief_*.csv, figures b1-b6
python src/run_belief.py                  # semantic version (embeddings; add --limit 20000 for a trial)

# 5. charts and notebook
for f in 1 2 3 4 5 6 7 8 9 10 12; do python src/figures/fig_f$f.py; done
python src/helpers/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb
```

`clean.py`, `make_frame.py`, `make_grief_frame.py` and `event_study.py` take `--test` to run on `data/sample_50k.parquet` first. Labels were produced with Claude (Anthropic) under a fixed codebook and validated by a blind second labelling pass.
