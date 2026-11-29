# AI psychosis on Reddit (HW4, team 6)

Research report on how Reddit communities talk about AI companionship, AI sentience and "AI psychosis": 2.4 million posts and comments from ten subreddits, May 2025 - August 2026. We describe discourse; we do not diagnose anyone.

- dataset: https://drive.google.com/file/d/15ZBKsgG8ZSuGAr_ync5AWa2hCbzgDejo/view?usp=sharing
- report: `report/report_template_v2.tex` (LaTeX), figures: `figures/`, analysis notebook: `notebooks/report.ipynb`
- every number used in the report, with its source file: `results/numbers_for_report.md`

## Layout

```
src/                 main pipeline 
src/figures/         one script per figure
src/helpers/         shared modules and utilities
  style.py           figure style (palette, fonts, titles), used by every figure
  lexicons.py        keyword lists (baseline for the label check)
  to_parquet.py      one-time csv -> parquet conversion
  compact_to_json.py converts compact label lines to json
  dataset_summary.py dataset totals for the report
  build_notebook.py  builds notebooks/report.ipynb
data/                derived data 
results/             small csv files behind every number and figure
figures/             final figures (pdf + png, 300 dpi)
docs/                labelling_prompt.md and possibly supporting docs
```

## Reproduce

```bash
pip install -r requirements.txt
# put ai_psychosis.csv into data/, then from the project root:
python src/helpers/to_parquet.py          # csv -> data/ai_psychosis.parquet
python src/clean.py                       # drop deleted authors and bots -> data/clean.parquet, sample
python src/make_frame.py                  # 1,600-text labelling frame -> data/label_batches/
#   labels: each batch is labelled with the codebook in docs/labelling_prompt.md into
#   data/label_out/batch_XX.txt, then: python src/helpers/compact_to_json.py data/label_out/batch_XX.txt
python src/merge_labels.py                # -> data/labels.parquet, results/label_counts.csv
python src/make_selfcheck.py              # 80 texts for the blind second pass -> data/selfcheck_out/
python src/stats.py validate              # agreement + keyword-list comparison -> results/validation.csv
python src/stats.py prevalence            # shares with author bootstrap -> results/prevalence.csv, qvalues.csv
python src/event_study.py                 # GPT-4o event study -> results/f5_*.csv
python src/make_grief_frame.py            # 137 extra partner texts for the grief analysis -> data/grief_batches/
python src/helpers/dataset_summary.py     # -> results/dataset_summary.csv
for f in 1 2 3 4 5 6 7 12; do python src/figures/fig_f$f.py; done
python src/helpers/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb
```

`clean.py`, `make_frame.py`, `make_grief_frame.py` and `event_study.py` accept `--test` to run on `data/sample_50k.parquet` first. Random seed 42 everywhere. Labels were produced by Claude (Anthropic) in a coding session, not through an API, and checked.