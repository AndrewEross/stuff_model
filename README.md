# Stuff+ Model

A pitch-quality grading model in the style of public Stuff+ metrics
(FanGraphs/PitchingBot style). Grades pitchers on 100 = average scale using
only the *physical* characteristics of a pitch (velo, movement, spin,
release point) — deliberately excluding plate location and count.

## Why this design

- **Target**: per-pitch run value (`delta_run_exp` from Statcast, sign-flipped
  so higher = better for the pitcher).
- **Features**: velocity, spin rate/axis, movement (pfx_x/pfx_z), release
  point, extension, trajectory components, pitch type, handedness, plus
  engineered features (velo/movement relative to the pitcher's own fastball
  — this matters a lot for how "nasty" a breaking ball reads).
- **Model**: gradient-boosted trees (XGBoost) with native categorical
  support for pitch type/handedness.
- **Aggregation**: predictions are averaged per pitcher (or per pitcher x
  pitch type), then shrunk toward league average using an empirical-Bayes
  weighting based on sample size, then scaled to a 100-average "+" stat.

Low per-pitch R² (often 0.01–0.05) is expected and fine — individual pitch
outcomes are extremely noisy (contact luck, defense, sequencing). What
matters is whether pitcher-level aggregates separate real signal from noise,
which `make_synthetic_data.py` + the validation step confirms works
correctly (0.98 correlation vs. known ground truth on synthetic data).

## Files

- `pull_data.py` — pulls raw Statcast pitch data via `pybaseball`. **Must be
  run somewhere with internet access to baseballsavant.com** (this can't run
  inside a network-restricted sandbox).
- `features.py` — feature engineering: cleaning, pitcher-relative features
  (velo/movement diff vs. own fastball), target construction.
- `train_model.py` — trains the XGBoost model, evaluates it, aggregates to
  pitcher-level grades, applies shrinkage, scales to Stuff+.
- `make_synthetic_data.py` — generates fake-but-structurally-realistic data
  for smoke-testing the pipeline without a real data pull. Not for real
  analysis.

## Usage (with real data)

```bash
pip install pybaseball xgboost scikit-learn pandas numpy

# 1. Pull raw data (needs real internet access)
python pull_data.py --start 2024-04-01 --end 2024-10-01 --out raw_pitches.parquet

# 2. Train and generate grades
python train_model.py --data raw_pitches.parquet --out stuff_plus_grades.csv

# Or grade each pitcher x pitch type separately (e.g. "his slider grades 130")
python train_model.py --data raw_pitches.parquet --by-pitch-type --out stuff_plus_by_pitch.csv
```

Outputs:
- `stuff_plus_grades.csv` — one row per pitcher (or pitcher x pitch type)
  with `n_pitches`, `avg_pred_rv`, `shrunk_rv`, `stuff_plus`.
- `stuff_plus_model.json` — the trained XGBoost model, reloadable with
  `xgb.XGBRegressor().load_model("stuff_plus_model.json")`.

## Suggested next steps / improvements

1. **Multi-season pooling**: pull 2-3 seasons so pitch-type sample sizes are
   large enough for stable per-pitch-type grades (`--by-pitch-type`).
2. **Arm angle**: Statcast now exposes estimated arm angle — worth adding,
   it's a strong Stuff+ predictor in public models.
3. **Better target**: try training against xwOBA-on-contact (two-stage:
   swing/whiff model + contact-quality model) instead of `delta_run_exp`
   directly — some public models find this cleaner since `delta_run_exp`
   bakes in count leverage.
4. **Year-over-year validation**: the real test of a Stuff+ model isn't
   in-season fit, it's whether a pitcher's Stuff+ in year N predicts his
   performance in year N+1 better than raw ERA does. Worth setting up that
   validation once you have multi-season data.
5. **Cross-validation instead of single split**: swap `train_test_split_by_pitcher`
   for `GroupKFold` to get more robust hold-out metrics.
