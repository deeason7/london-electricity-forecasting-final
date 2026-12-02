# London Electricity Forecasting

CS 4347 · Fall 2026 · Dr. Jelena Tešić

Forecast next-hour electricity use in kWh for known London households. The study covers 84.17 million readings from 5,566 households and compares persistence, Ridge regression, and random forest on three expanding chronological validation folds and a separate holdout.

## Submission files

- [Final report PDF](reports/Joint_Final_Report.pdf) · [Report source](reports/Joint_Final_Report.md) · [Approved proposal](docs/Approved_Project_Proposal.pdf)
- [Final 10-slide PowerPoint](presentation/Joint_Final_Slides.pptx) · [16-page PDF of the original benchmark presentation](presentation/Joint_Final_Slides_16_Pages.pdf)
- [Modeling notebook](notebooks/London_Electricity_Models.ipynb) · [Validation score evidence](reports/audit_validation/validation_score_audit.csv) · [Holdout baseline evidence](reports/audit_holdout/holdout_persistence.json)

## Results

Validation scores give equal weight to each of the three folds. All errors are in kWh.

| Split and model | MAE | RMSE | Evidence |
|---|---:|---:|---|
| Validation · previous hour | 0.16583 | 0.35956 | Independently reproduced from prepared features |
| Validation · full-history Ridge | 0.15083 | 0.29509 | Reconciled from saved predictions |
| Validation · full-history forest | **0.14533** | **0.28646** | Reconciled from saved predictions |
| Holdout · previous hour | 0.19688 | 0.42299 | Independently reproduced on 15,203,490 eligible rows |
| Holdout · full-history forest | **0.17017** | **0.33391** | Reported by the modeling notebook |

The original full-history forest reduced mean-fold validation MAE by 12.4% relative to previous-hour persistence. Omitting the weekly lag increased MAE by 0.00420 kWh and shortened the lookback from 168 to 24 hours on the matched ablation. The original run used a household mean that included the training row's own target. [Original ablation and resource evidence](reports/Joint_Final_Report.md#original-matched-ablations-and-resource-tradeoffs)

Supplementary validation used the same complete known-household evaluation cohorts. One-hot household Ridge improved from 0.24209 to 0.15081 kWh MAE when history was added to the calendar and household inputs. A forest with chronological household encoding sampled up to 128 training rows per household after an earlier calibration block. Depth 12 and 16 trees achieved 0.14391 kWh MAE with 1.23 GiB peak process memory across the tuning run. The original notebook supplies the held-out forest result. [Ridge evidence](reports/corrected_benchmark/ridge_validation.csv) · [Forest evidence](reports/corrected_benchmark/forest_validation.csv)

## Reproduce the analysis

### Environment and data

Use Python 3.11 or newer. Run the following from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/download_data.py
python src/prepare.py
python src/verify_outputs.py
```

The downloader verifies the source checksum. Preparation writes `data/processed/features/`, including exact hourly lags and known calendar features. The committed sample is intended for schema and interface checks. Use the full feature shards for model fitting and score verification. [Data manifest](data/manifest.json) · [Split dates](data/splits.json) · [Dataset license](DATA_LICENSE.txt)

### Figures, persistence, and report

```bash
python src/final_data_review.py
python src/plot_final_evidence.py
python src/audit_persistence.py --features data/processed/features
python src/holdout_baseline.py --features data/processed/features \
  --output reports/audit_holdout/holdout_persistence.json
python src/plot_error_analysis.py
python src/render_report.py
```

The error analysis plots use the committed grouped validation tables. For subgroup RMSE, the code pools squared errors before taking the square root.

### Models and prediction checks

Run the [modeling notebook](notebooks/London_Electricity_Models.ipynb) from the repository root or set `PROJECT_ROOT` in the notebook environment. The configuration cell also accepts `FEATURES_DIR` and `RESULTS_DIR` overrides. The original benchmark used Colab High-RAM. The default output directory is `outputs/models/`.

The supplementary scripts fit and score on the development folds using the same prepared features. Their default output is `reports/corrected_benchmark/`. Pass `--output` to compare a fresh run with the committed evidence.

```bash
python src/ridge_benchmark.py --output outputs/ridge_validation
python src/corrected_forest.py --output outputs/forest_validation
```

The repository contains the original score summaries and grouped audit results. A row-level replay uses a directory containing only `predictions_full.parquet`, `predictions_no_lag168h.parquet`, and `predictions_no_roll24h.parquet`. Pass `test_predictions.parquet` separately. The original notebook writes all four exports.

```bash
python src/audit_final_validation.py \
  --features data/processed/features \
  --results reports/radha_final_results/radha_results.csv \
  --predictions /path/to/validation_parquets \
  --output outputs/validation_audit

python src/verify_holdout.py \
  --features data/processed/features \
  --predictions /path/to/test_predictions.parquet \
  --output outputs/holdout_audit.json
```

## Contributors

| Contributor | Work |
|---|---|
| [Deeason Sitaula](https://github.com/deeason7) (`zmb49`) | Source audit, preparation and tests, exploratory analysis, independent cohort and persistence checks, and report and presentation assembly |
| [Radha Yadav](https://github.com/Radha7-alt) (`nev35`) | Chronological splits, model fitting, ablations, held-out evaluation, validation prediction reconciliation, error analysis, and report and presentation assembly |

## Data sources

- The hourly Parquet is from the [OpenSynth / TU Delft electricity consumption collection](https://huggingface.co/datasets/OpenSynth/TUDelft-Electricity-Consumption-1.0).
- The original meter measurements are from [UK Power Networks’ Low Carbon London project](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d).
