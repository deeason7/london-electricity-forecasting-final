# Forecasting next-hour electricity use from London smart meters

**Deeason Sitaula (zmb49)** · Data preparation, EDA, independent baseline and coverage checks, report and slides

**Radha Yadav (nev35)** · Chronological validation, modeling, ablations, held-out evaluation, report and slides

CS 4347 · Fall 2026 · Dr. Jelena Tešić

## Abstract

Household electricity use changes over the day and throughout the year. We compare persistence rules, Ridge regression, and random forests for rolling one-hour-ahead forecasts from London smart meters. We prepared 84.17 million hourly readings from 5,566 households. Deeason independently reproduced nine persistence score pairs. Radha reconciled 253,456,371 saved validation predictions across 27 model-fold combinations, including 18 learned-model and nine persistence checks. The full-history forest had the lowest reconciled mean-fold MAE, 0.14533 kWh, 12.4% below the verified previous-hour baseline of 0.16583 kWh. Removing the weekly lag raised MAE by 0.00420 kWh and shortened the lookback from 168 to 24 hours. On the held-out period, Radha reported a forest MAE of 0.17017 kWh against an independently reproduced 0.19688 kWh for persistence. A household-hour audit of the forest holdout export remains pending.

## Forecasting task

Predict consumption in kWh during hour *t* for a household represented in training. At each update, the available meter readings extend through *t−1*, including readings observed since the model was fitted, and the calendar for *t* is already known. This is supervised regression on consumption level. On 36,270,600 common first-fold training rows, the previous-hour reading is zero 413,680 times (1.14%). Those cases make relative change undefined. The file has household identifiers and source-clock timestamps. Weather and finer location information were outside the input set.

## Data and feature preparation

We used the OpenSynth / TU Delft UK 60-minute Parquet file, derived from UK Power Networks' Low Carbon London project. The 84,165,932 finite measurements exceed the course's 10-million-float requirement. The source spans November 23, 2011, 09:00 through February 28, 2014, 00:00. We preserve its timezone-naive clock. The source audit found zero missing or off-hour timestamps and zero missing, nonfinite, or negative targets. Nine conflicting household-hours contributed 18 removed readings, leaving 84,165,914 cleaned observations. We retain valid zeros and the upper tail.

Preparation builds a separate hourly grid for each household and leaves gaps unfilled. Predictors are `lag_1h`, `lag_24h`, `lag_168h`, and `rolling_mean_24h` from all 24 observed hours *t−24* through *t−1*, plus cyclic hour, weekday and month and a weekend indicator. Household ID supplies the category for learned models. The 44 shards contain 83,231,436 rows with all four history features (98.89% of cleaned rows) from 5,561 households. Ten automated preparation tests passed, and a source lookup verified the target and all four history predictors at 240 household-hours across 12 households.

<!-- pagebreak -->

## Exploratory data analysis

The consumption summaries use 37,203,437 cleaned observations from 5,557 households in the first training window, ending just before February 20, 2013, 14:00. Mean use is 0.432 kWh per hour (SD 0.577). Mean demand peaks around 19:00 at 0.655–0.656 kWh on both day types. January averages 0.527 kWh versus 0.337 kWh in August. These patterns motivate calendar inputs. Monthly comparisons also reflect which households were observed.

![Figure 1. First-training-window mean load and rate of readings at or above 5 kWh, by day type and hour.](final_evidence/figures/calendar_and_spikes.png)

The 50,577 readings at or above 5 kWh account for 0.136% of observations and 2.04% of energy in this window. Their rate peaks near 0.4% at 01:00 on both day types. The relative rarity and size of these readings motivate reporting RMSE alongside MAE and auditing the demand bands separately.

![Figure 2. Study-wide household coverage and first-training-window mean consumption by household.](final_evidence/figures/household_variation.png)

The median household contributes 15,613 cleaned hours across the study. Among households with at least 168 observations in the first training window, the 10th and 90th percentiles of household mean use are 0.150 and 0.799 kWh. This spread motivates a categorical household effect. History eligibility accounts for differences in coverage.

<!-- pagebreak -->

## Chronological validation and model design

The 1-hour lag has the strongest within-household association with the target (Pearson *r* = 0.661), followed by the 24-hour lag (0.534), the weekly lag (0.504), and the 24-hour mean (0.397). We centered each variable within each household on the same 36,270,600 training rows. These associations motivate the previous-hour baseline and the feature-drop tests.

![Figure 3. Pooled and within-household lag associations on common first-fold training rows.](final_evidence/figures/lag_diagnostics.png)

The three validation folds use expanding training windows starting November 23, 2011, 09:00. All cutoffs below are in 2013 on the source clock. Training ends and evaluation ends are exclusive. Each evaluation starts seven days after its training cutoff. The final test includes the last source hour on February 28, 2014, 00:00. Each split requires complete history and a household with eligible training rows for that split.

| Split | Train end | Evaluation start | Known evaluation rows | Unseen rows filtered |
|---|---|---|---:|---:|
| Fold 1 | Feb 20 14:00 | Feb 27 14:00 | 9,824,544 | 3,742 |
| Fold 2 | May 14 08:00 | May 21 08:00 | 9,691,579 | 1,806 |
| Fold 3 | Aug 5 02:00 | Aug 12 02:00 | 8,645,696 | 531 |
| Holdout | Oct 19 21:00 | Oct 26 21:00 | 15,203,490 | 8,528 |

Folds 1–3 validate until the following training cutoff. The independent eligibility table reconciles the notebook counts, including 36,270,600, 47,016,649, and 57,611,544 training rows, respectively. This uses the full source population subject to each split's eligibility rules.

<!-- pagebreak -->

## Model fitting and limitations

Ridge provides a regularized linear comparison with training-fitted scaling and α = 1. The forest can learn nonlinear splits and interactions among calendar and history inputs. It uses 100 trees, depth 10, minimum leaf size 20, and seed 4347. These settings were held fixed across variants. The project plan called for a depth and tree-count sweep, which was skipped. Selection concerned the model family and the history features.

The notebook replaces household ID with its training-window target mean. This provides a compact categorical representation. For training rows the mean includes each row's own response and later responses within the fold, which introduces target leakage into the training features. Its effect on the scores is unmeasured. Validation and test rows use the corresponding training-window mappings. The notebook computes a fallback mean on the full dataset, but the known-household filter leaves it unused for the scored cohorts. A chronological rerun would compute each training encoding from earlier observations and use a training-only fallback. Sparse one-hot household features are another option for Ridge.

The planned full-population calendar-plus-categorical-household Ridge experiment was skipped. The uploaded Ridge variants all use consumption history. The preliminary model with calendar and ordinal household ID gave 0.29019 kWh mean-fold MAE versus 0.15222 kWh with history on the same preliminary cohort. The categorical rerun remains necessary to isolate the value of adding all history under the final encoding.

## Full-population validation results

The persistence rules forecast *y(t−1)*, *y(t−24)*, or *y(t−168)*. Deeason independently recomputed mean absolute error (MAE) and root mean squared error (RMSE) from the feature shards on 28,161,819 shared validation household-hours. All nine score pairs matched the run CSV within 0.000005 kWh. Radha's saved-prediction reconciliation covers nine configurations across three folds. Its committed score and subgroup tables reconcile to the run CSV, with a maximum score difference below 0.000005 kWh. Repeating the learned-model row checks independently requires the three original validation Parquets.

![Figure 4. Independently recomputed persistence scores on the full known-household validation cohorts.](joint_evidence/full_population_persistence.png)

<!-- pagebreak -->

### Model comparison

The table averages the three fold scores equally. Persistence uses the independent audit. Learned configurations use Radha's reconciled scores.

| Configuration | Mean MAE (kWh) | Mean RMSE (kWh) | Evidence |
|---|---:|---:|---|
| Previous hour | 0.16583 | 0.35956 | Verified |
| Previous day | 0.19886 | 0.41558 | Verified |
| Previous week | 0.20720 | 0.42694 | Verified |
| Ridge, full history | 0.15083 | 0.29509 | Reconciled by Radha |
| Ridge, omit 24h mean | 0.15186 | 0.29617 | Reconciled by Radha |
| Ridge, omit weekly lag | 0.15584 | 0.30345 | Reconciled by Radha |
| Forest, full history | 0.14533 | 0.28646 | Reconciled by Radha |
| Forest, omit 24h mean | 0.14639 | 0.28820 | Reconciled by Radha |
| Forest, omit weekly lag | 0.14953 | 0.29185 | Reconciled by Radha |

The full forest had the lowest reconciled MAE and RMSE in every fold. Its mean-fold MAE was 12.4% below previous-hour persistence and 3.6% below full-history Ridge. The comparison uses three complete, matched validation cohorts.

![Figure 5. Overall validation comparison of persistence, full-history Ridge, and full-history forest. Values give equal weight to the three folds.](joint_evidence/validation_model_comparison.png)

<!-- pagebreak -->

## Matched ablations and resource tradeoffs

Each experiment drops one history feature while holding eligibility, rows, encoding, and forest settings fixed. Error deltas use Radha's reconciled fold scores. The timer covers forest fit, prediction, scoring, and prediction logging. Feature assembly and Parquet writes are outside that timer.

| Forest input | Δ mean MAE (kWh) | Δ mean RMSE (kWh) | Logged time across folds | Lookback |
|---|---:|---:|---:|---:|
| Full history | — | — | 17,198 s | 168 h |
| Omit 24h mean | +0.00106 | +0.00174 | 15,719 s | 168 h |
| Omit weekly lag | +0.00420 | +0.00539 | 15,961 s | 24 h |

Dropping the rolling mean had the smaller accuracy penalty and reduced logged runtime by 8.6%. Dropping the weekly lag reduced logged runtime by 7.2% and shortens the raw-history requirement to 24 hours. Each drop removes one of 12 float32 predictor columns, saving an estimated 184–265 MB across the train and validation design matrices in a fold. This covers the predictor array payload. Data frames, tree objects, and other allocations contribute to total memory. The notebook used a 25 GB Colab High-RAM runtime and did not measure peak RAM.

If eligibility were recomputed for the reduced feature sets, dropping only the weekly lag would add 799,488 first-fold training rows (37,070,088 total). Dropping only the rolling mean would add 88 (36,270,688 total). These counts describe potential cohorts. The matched accuracy and timing comparisons used 36,270,600 first-fold training rows for every configuration.

<!-- pagebreak -->

## Held-out evaluation

Radha selected the full-history forest by lowest mean-fold validation MAE. Her notebook records fitting on 67,146,218 rows from 5,558 households before October 19, 2013, 21:00, then scoring the held-out period beginning October 26, 2013, 21:00. Deeason independently reconstructed the known-household cohort from the feature shards and computed previous-hour persistence. The forest scores come from Radha's held-out summary. The comparable cohort sizes agree at aggregate level. Exact household-hour and actual-value agreement for the forest awaits the test Parquet.

| Held-out result | Previous hour, verified | Random forest, reported |
|---|---:|---:|
| MAE (kWh) | 0.19688 | **0.17017** |
| RMSE (kWh) | 0.42299 | **0.33391** |
| Known evaluation rows | 15,203,490 | 15,203,490 |
| Known evaluation households | 5,197 | 5,197 |
| Unseen household rows filtered | 8,528 | 8,528 |

Using the reported forest scores, the comparison implies 13.6% lower MAE and 21.1% lower RMSE than persistence. The reported forest holdout MAE was 0.02484 kWh above mean-fold validation MAE. The October–February holdout covers a different mix of months. This comparison does not quantify how much seasonality contributed to the increase.

<!-- pagebreak -->

## Full-population error analysis

The plots use Radha's full-population grouped validation statistics. Each subgroup pools rows across folds, weighting absolute errors by row count and pooling squared errors before taking the square root. The three displayed models share the same 28,161,819 household-hours. This identifies differences in error magnitude across hours, seasons, observed demand, and households.

![Figure 6. Full-population validation MAE and RMSE by source-clock hour.](joint_evidence/errors_by_hour.png)

![Figure 7. Full-population validation MAE by season, with evaluation row counts.](joint_evidence/errors_by_season.png)

The forest's hourly MAE ranges from 0.052 kWh at 03:00 to 0.217 kWh at 18:00. Its seasonal MAE is 0.128 kWh in summer, 0.143 in autumn, 0.164 in spring, and 0.191 in winter. Winter covers only 185,050 validation household-hours compared with 6,128,470 in autumn, so seasonal conclusions depend on coverage.

<!-- pagebreak -->

![Figure 8. Full-population validation MAE by observed demand. These bins use actual demand after forecasting.](joint_evidence/errors_by_consumption.png)

![Figure 9. Full-population validation errors across households. Each household has equal representation in the distribution.](joint_evidence/errors_by_household.png)

At 5 kWh and above, the forest has 1.695 kWh MAE versus 2.308 kWh for persistence on 22,406 household-hours. Its mean signed error is −1.557 kWh, indicating underprediction on these large loads. Across the full validation set it improves on previous-hour persistence for 4,708 of 5,450 evaluated households.

The earlier 500-household run used ordinal IDs. Its pilot comparison excludes 602 unseen fold-2 household-hours. The figures above use the full-population evaluation cohorts.

<!-- pagebreak -->

## Team contributions and next steps

| Team member | Contributions and deliverables |
|---|---|
| Deeason Sitaula (zmb49) | Source audit, cleaning, features, preparation tests, expanded EDA, eligibility and persistence checks, preliminary prediction audit, independent holdout persistence reconstruction, and joint report and presentation assembly. |
| Radha Yadav (nev35) | Chronological validation design, baseline and learned-model runs, final notebook and score summaries, feature ablations, model selection and held-out evaluation, validation prediction reconciliation (27 model-fold combinations), validation error analysis, and joint report and presentation assembly. |

| Milestone | Next action |
|---|---|
| Prediction verification | Compare the saved validation and holdout predictions with the prepared household-hour keys, actual values, and score summaries when the raw exports are accessible. |
| Modeling follow-up | Radha can evaluate chronological household encodings and a calendar-only Ridge comparison using the development folds. Record any rerun separately from the original holdout. |
| Final submission | Both teammates review the report, presentation, and code, then submit individual copies in Canvas. |

## Mitigation plan

| Risk | Mitigation applied |
|---|---|
| Laptop memory insufficient for full dataset | Google Colab Pro High-RAM (25 GB); float32 arrays; batch data loading |
| Large prediction files exceed GitHub limit | Keep Parquets in shared storage and preserve the aggregate CSV and JSON audit records in the repository. |
| Household encoding leakage | Disclose the training-row leakage and unmeasured impact. A future rerun can use earlier-block encoding and a training-only fallback. |
| Unknown-household contamination | Known-household filter applied in every fold and holdout |
| Holdout reused during development | The notebook records evaluation after selection. Keep future tuning on development folds and document any further holdout evaluation. |
| A teammate or the large exports are unavailable | Both teammates have the report source, model notebook, preparation pipeline and committed score evidence. Preserve verified baselines and the provenance labels for learned results. |

## References and reproducibility

- [OpenSynth / TU Delft hourly electricity dataset](https://huggingface.co/datasets/OpenSynth/TUDelft-Electricity-Consumption-1.0) and [Greater London Authority / UK Power Networks Low Carbon London source](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d).
- [Scikit-learn lagged-feature forecasting example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) and [Breiman (2001), Random Forests](https://doi.org/10.1023/A:1010933404324).
- The workflow uses Python, NumPy, pandas, PyArrow, Matplotlib, and scikit-learn. See [setup and run commands](../README.md), [package versions](../requirements.txt), and [the model notebook](../notebooks/London_Electricity_Models.ipynb).
- [Cohort counts](final_evidence/fold_eligibility.csv), [persistence audit](joint_evidence/persistence_score_audit.csv), [validation score audit](audit_validation/validation_score_audit.csv), [verified holdout baseline](audit_holdout/holdout_persistence.json), and [reported forest test summary](radha_final_results/final_test_summary.json).
