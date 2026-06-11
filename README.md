# Ordinal Calibration 

Post-processing calibration for recommender lists on **ordinal attributes** (popularity buckets, release era, etc.). Extends Steck-style greedy reranking with order-insensitive metrics (KL, JS, Hellinger) and order-sensitive metrics (W1, MW-L1, cumulative JS).



## Requirements

- Python 3.10+
- See [`requirements.txt`](requirements.txt)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set `PYTHONHASHSEED=42` for reproducible RecBole training.

## Data

Datasets are **not** bundled. Place files in:

- [`dataset_ml-1m/README.md`](dataset_ml-1m/README.md) — MovieLens 1M ([download](https://grouplens.org/datasets/movielens/1m/))
- [`dataset_music4all_onion/preprocessed_2019/README.md`](dataset_music4all_onion/preprocessed_2019/README.md) — Music4All 2019 slice ([download](https://zenodo.org/records/20639115))

## Quick start

**MovieLens** (default 80/20 split, all models, `popularity`):

```bash
PYTHONHASHSEED=42 python experiments/run_pipeline.py --save-per-user
python experiments/run_stat_tests.py --dataset movielens_1m --attribute popularity
```

**Music4All** (full user slice, tuned params):

```bash
PYTHONHASHSEED=42 python experiments/run_pipeline.py \
  --dataset music4all_onion_2019 \
  --music4all-max-users -1 \
  --params-file results/music4all_onion_2019/best_params_music4all.json \
  --test-ratio 0.1 \
  --save-per-user
```

**Pipeline + Wilcoxon tests** (implies `--save-per-user`):

```bash
PYTHONHASHSEED=42 python experiments/run_pipeline.py --with-stats
```

Full CLI reference: [`experiments/README.md`](experiments/README.md).

## Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `step1_generate_baseline.py` | Train BPR / ALS / ItemKNN / DeepMF → save `baseline_data.pkl` |
| 2 | `step2_calibrate.py` | Steck rerank over 6 metrics × λ grid → CSV (+ optional per-user tables) |
| — | `run_pipeline.py` | Step 1 + Step 2 per attribute; `--with-stats` runs Wilcoxon tests |
| — | `run_stat_tests.py` | Paired Wilcoxon on per-user exports |

**Models:** BPR, ItemKNN, DeepMF (RecBole); ALS (`implicit`).

**Calibration metrics:** `kl`, `js`, `hellinger`, `w1`, `mw_l1`, `cumulative_js`.

**λ grid:** `0.0, 0.2, 0.5, 0.8, 0.9, 1.0`.

## Project layout

```
calibration/          Steck reranking + divergence metrics
data/                 Loaders, preprocessing, sparse matrices
evaluation/           Relevance + calibration metrics + stat tests
recommenders/         ALS (implicit), BPR/ItemKNN/DeepMF (RecBole)
experiments/          Pipeline scripts and shared config
results/
  best_params.json
  music4all_onion_2019/best_params_music4all.json
```

## Outputs

Under `results/<dataset>/<attribute>/`:

| Artifact | Produced by |
|----------|-------------|
| `baselines/<Model>/baseline_data.pkl` | Step 1 |
| `experiment_results_<Model>.csv` | Step 2 |
| `per_user/<Model>/per_user__metric=...__lambda=....csv.gz` | Step 2 with `--save-per-user` |
| `stat_tests_*.csv` | `run_stat_tests.py` |

Music4All baselines live under `popularity/baselines/` and are reused for `popularity_206020`.

| Dataset key | Attributes | 
|-------------|------------|
| `movielens_1m` | `popularity`, `popularity_206020`, `release_literature` |
| `music4all_onion_2019` | `popularity`, `popularity_206020` | 
