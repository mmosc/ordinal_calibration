# Experiments

**Step 1** — train BPR / ALS / ItemKNN / DeepMF, save `baseline_data.pkl` per model.  
**Step 2** — Steck calibration (6 metrics × λ grid) per ordinal attribute, no retraining.

## Run

```bash
# Default: MovieLens, all models & attributes
PYTHONHASHSEED=42 python experiments/run_pipeline.py --save-per-user

# Music4All
PYTHONHASHSEED=42 python experiments/run_pipeline.py \
  --dataset music4all_onion_2019 \
  --music4all-max-users -1 \
  --params-file results/music4all_onion_2019/best_params_music4all.json \
  --test-ratio 0.1 \
  --save-per-user

# Step 2 only
python experiments/run_pipeline.py --skip-step1 --dataset music4all_onion_2019

# Pipeline + all stat-test modes (implies --save-per-user)
PYTHONHASHSEED=42 python experiments/run_pipeline.py --with-stats
```

Use `--help` on any script for full flags. Common ones: `--models`, `--attributes`, `--step2-models`, `--test-ratio`, `--skip-step1`, `--save-per-user`, `--with-stats`.

## Separate steps

```bash
python experiments/step1_generate_baseline.py --model BPR
python experiments/step2_calibrate.py --all --attribute popularity
```

Step 1 flags (`--dataset`, `--params-file`, `--test-ratio`, `--music4all-max-users`, …) match `run_pipeline.py`.

## Statistical tests

After Step 2 with `--save-per-user`:

```bash
python experiments/run_stat_tests.py --dataset movielens_1m --attribute popularity
python experiments/run_stat_tests.py --mode sens-ins-grid --dataset music4all_onion_2019 --attribute popularity
```

Modes: `champion` (default), `sens-ins-grid` (3×3 pairs), `fixed-pair` (MW-L1 vs JS).  
CV rollup: `aggregate_cv_stat_tests.py`.  
Or run all modes after the pipeline: `run_pipeline.py --with-stats`.

## Outputs

```
results/<dataset>/<attribute>/
  experiment_results_<Model>.csv
  per_user/<Model>/              # with --save-per-user
results/<dataset>/popularity/baselines/<Model>/baseline_data.pkl   # Step 1 (shared for M4 long-tail)
```
