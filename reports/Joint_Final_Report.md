# Forecasting Next-Hour Electricity Use from London Smart Meters

## 1. Title & Team Information

CS 4347 · Fall 2026 · Dr. Jelena Tešić · Texas State University

Final submission · December 3, 2026

**Deeason Sitaula (zmb49)** · Data preparation, exploratory analysis, independent verification, and final report integration

**Radha Yadav (nev35)** · Chronological validation, baseline and model fitting, error analysis, and holdout evaluations

## 2. Abstract

Short-term household electricity forecasts help characterize when demand is predictable and when an unusual load is hard to anticipate. We evaluated three persistence rules, Ridge regression, and random forests on 84.17 million hourly readings from 5,566 London households. Adding consumption history to one-hot household Ridge reduced mean-fold validation MAE by 37.7%. The original full-history forest achieved 0.14533 kWh validation MAE, with a training-row household-encoding limitation. A smaller forest using earlier household readings for calibration achieved 0.14391 kWh during validation tuning. On the reserved holdout the chronological forest achieved 0.17019 kWh MAE and 0.33773 kWh RMSE, versus 0.19688 and 0.42299 kWh for previous-hour persistence. We verified the chronological forest scores from Radha’s prediction export against the exact eligible holdout cohort.

## 3. Problem Statement

Our aim is to forecast the continuous electricity consumption level of a known household during hour *t*, in kWh. We make a new forecast each hour using meter readings available through *t−1*, including readings observed since model fitting, and calendar information known for *t*. This setup supports operational one-hour forecasts and a direct comparison with persistence.

The proposal called for a full-source audit and a comparison of past-reading features with simple models. The pilot surfaced unseen households and the need for categorical household effects. We responded to those findings and instructor feedback by expanding the EDA, using a common known-household cohort within each fold, and comparing calendar and household inputs with and without consumption history.

Absolute change is *y(t) − y(t−1)*. Relative change divides this difference by *y(t−1)* and is undefined on the 413,680 first-fold training rows (1.14%) where the previous reading was zero. We model consumption level and report improvements as relative reductions in forecast error. The hourly source contains neither household geocodes nor aligned weather fields. The final forecasts use household, calendar, and past-meter features.

<!-- pagebreak -->

## 4. Dataset Exploration

### Source and preparation

We used the OpenSynth / TU Delft UK 60-minute Parquet file, derived from UK Power Networks' Low Carbon London project. The 84,165,932 finite measurements exceed the course's 10-million-float requirement. The source spans November 23, 2011, 09:00 through February 28, 2014, 00:00. We preserve its timezone-naive clock. The source audit found zero missing or off-hour timestamps and zero missing, nonfinite, or negative targets. Nine conflicting household-hours contributed 18 removed readings, leaving 84,165,914 cleaned observations. We retain valid zeros and the upper tail.

Preparation builds a separate hourly grid for each household and leaves gaps unfilled. Predictors are `lag_1h`, `lag_24h`, `lag_168h`, and `rolling_mean_24h` from all 24 observed hours *t−24* through *t−1*, plus cyclic hour, weekday and month and a weekend indicator. Household ID supplies the category for learned models. The 44 shards contain 83,231,436 rows with all four history features (98.89% of cleaned rows) from 5,561 households. Ten automated preparation tests passed, and a source lookup verified the target and all four history predictors at 240 household-hours across 12 households.

The sample shipped with the code covers ten household IDs in January 2013 and is for interface checks. The population statistics and fitted model results use the full feature shards or the documented forest sample. The original UK dataset is hourly tabular data derived from the Low Carbon London smart-meter study.

### From proposal to final experiment

| Instructor feedback | Response |
|---|---|
| Clarify whether the task is regression and consider calendar, location, weather, and changes in use | Forecast the continuous next-hour level. Use the source clock and explain the available fields and zero-load issue. |
| Expand EDA and baselines | Summarize calendar and household patterns, load spikes, and lag associations. Compare three persistence rules and calendar-plus-household Ridge. |
| Treat household ID as categorical and use the full population | Prepare all 5,566 source households. Use categorical household means in the original run, one-hot effects in supplementary Ridge, and earlier-block means in the supplementary forest. |
| Exclude unseen validation households | Identify eligible training households separately in each fold and in the final train window. Quantify exclusions, including 1,806 in full-population fold 2. |
| Remove weekly lag and the 24-hour mean one at a time | Hold cohorts and model settings fixed, then report the error, lookback, runtime, and memory tradeoffs. |

<!-- pagebreak -->

### Calendar patterns and household variation

The consumption summaries use 37,203,437 cleaned observations from 5,557 households in the first training window, ending just before February 20, 2013, 14:00. Mean use is 0.432 kWh per hour (SD 0.577). Mean demand peaks around 19:00 at 0.655–0.656 kWh on both day types. January averages 0.527 kWh versus 0.337 kWh in August. These patterns motivate calendar inputs. Monthly comparisons also reflect which households were observed.

![Figure 1. First-training-window mean load and rate of readings at or above 5 kWh, by day type and hour.](final_evidence/figures/calendar_and_spikes.png)

The 50,577 readings at or above 5 kWh account for 0.136% of observations and 2.04% of energy in this window. Their rate peaks near 0.4% at 01:00 on both day types. The relative rarity and size of these readings motivate reporting RMSE alongside MAE and auditing the demand bands separately.

![Figure 2. Study-wide household coverage and first-training-window mean consumption by household.](final_evidence/figures/household_variation.png)

The median household contributes 15,613 cleaned hours across the study. Among households with at least 168 observations in the first training window, the 10th and 90th percentiles of household mean use are 0.150 and 0.799 kWh. This spread motivates a categorical household effect. History eligibility accounts for differences in coverage.

<!-- pagebreak -->

### Associations with consumption history

The 1-hour lag has the strongest within-household association with the target (Pearson *r* = 0.661), followed by the 24-hour lag (0.534), the weekly lag (0.504), and the 24-hour mean (0.397). We centered each variable within each household on the same 36,270,600 training rows. These associations motivate the previous-hour baseline and the feature-drop tests.

![Figure 3. Pooled and within-household lag associations on common first-fold training rows.](final_evidence/figures/lag_diagnostics.png)

## 5. Methodology

### Chronological evaluation

The three validation folds use expanding training windows starting November 23, 2011, 09:00. Training and evaluation end times are exclusive. Each evaluation starts seven days after its training cutoff. Each split requires complete history and a household with eligible training rows for that split. The final fit and third validation fold end seven days before the holdout begins. The holdout includes the last source hour.

| Split | Train end | Evaluation start | Evaluation end | Known rows | Unseen rows |
|---|---|---|---|---:|---:|
| Fold 1 | Feb 20, 14:00 | Feb 27, 14:00 | May 14, 08:00 | 9,824,544 | 3,742 |
| Fold 2 | May 14, 08:00 | May 21, 08:00 | Aug 5, 02:00 | 9,691,579 | 1,806 |
| Fold 3 | Aug 5, 02:00 | Aug 12, 02:00 | Oct 19, 21:00 | 8,645,696 | 531 |
| Holdout | Oct 19, 21:00 | Oct 26, 21:00 | Feb 28, 2014, 01:00 | 15,203,490 | 8,528 |

Cutoffs are in 2013 unless a year is shown and use the timezone-naive source clock. The full eligible training cohorts contain 36,270,600, 47,016,649, and 57,611,544 rows in folds 1–3, respectively. The final training cohort contains 67,146,218 rows.

<!-- pagebreak -->

### Baseline Approach

Previous-hour, previous-day, and previous-week persistence predict *y(t−1)*, *y(t−24)*, and *y(t−168)*. Each rule scores the complete, known-household cohort used by the learned models. Ridge is a regularized linear comparison. The original implementation standardizes predictors using the training window and fixes α at 1. Supplementary Ridge fits a global intercept and penalized one-hot household effects with training-fitted scales. Batch cross-products use every eligible fit row while keeping the household design compact.

### Improved Methods

The original forest uses 100 trees, maximum depth 10, minimum leaf size 20, and seed 4347. The fixed settings make the one-feature ablations comparable. Its training-window household mean includes the training row’s own target and later targets in that window. The original evaluation rows use training-window mappings. Known-household filtering leaves the notebook’s full-source fallback unused on the scored rows.

The supplementary forest estimates each household mean from its earliest eligible fit-window readings, taking the smaller of 168 readings and half the available eligible rows. It samples up to 128 later rows per household without replacement using seed 4347. A singleton uses a fixed zero prior. This keeps fit-row targets out of their own household features. We evaluated depths 8 and 12 and tree counts 8 and 16, with minimum leaf size 20, on the three validation folds. Depth 12 with 16 trees was selected by lowest mean-fold MAE before the follow-up holdout run. We kept validation and holdout cohorts fixed across methods.

<!-- pagebreak -->

## 6. Experimental Results and Comparative Analysis

### Original validation and baseline comparisons

The table weights the three folds equally. Persistence was independently reproduced on 28,161,819 shared rows. All nine score pairs agreed within 0.000005 kWh. Radha reconciled the learned-model scores from saved predictions. Independent row replay requires the original validation Parquets.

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

![Figure 4. Overall validation comparison of persistence, full-history Ridge, and full-history forest. Values give equal weight to the three folds.](joint_evidence/validation_model_comparison.png)

<!-- pagebreak -->

### Original matched ablations and resource tradeoffs

Each experiment drops one history feature while holding eligibility, rows, encoding, and forest settings fixed. Error deltas use Radha's reconciled fold scores. The timer covers forest fit, prediction, scoring, and prediction logging. Feature assembly and Parquet writes are outside that timer.

| Forest input | Δ mean MAE (kWh) | Δ mean RMSE (kWh) | Logged time across folds | Lookback |
|---|---:|---:|---:|---:|
| Full history | — | — | 17,198 s | 168 h |
| Omit 24h mean | +0.00106 | +0.00174 | 15,719 s | 168 h |
| Omit weekly lag | +0.00420 | +0.00539 | 15,961 s | 24 h |

Dropping the rolling mean had the smaller accuracy penalty and reduced logged runtime by 8.6%. Dropping the weekly lag reduced logged runtime by 7.2% and shortens the raw-history requirement to 24 hours. Each drop removes one of 12 float32 predictor columns, saving an estimated 184–265 MB across the train and validation design matrices in a fold. This covers the predictor array payload. Data frames, tree objects, and other allocations contribute to total memory. The notebook used a 25 GB Colab High-RAM runtime and did not measure peak RAM.

If eligibility were recomputed for the reduced feature sets, dropping only the weekly lag would add 799,488 first-fold training rows (37,070,088 total). Dropping only the rolling mean would add 88 (36,270,688 total). These counts describe potential cohorts. The matched accuracy and timing comparisons used 36,270,600 first-fold training rows for every configuration.

![Figure 5. Independently recomputed MAE and RMSE for three persistence rules, by expanding validation fold.](joint_evidence/full_population_persistence.png)

<!-- pagebreak -->

### Supplementary validation

Each supplementary configuration scored the same 28,161,819 complete known-household validation rows. One-hot Ridge tests the effect of adding consumption history on matched rows and checks both one-feature drops.

| Ridge inputs | Mean MAE (kWh) | Mean RMSE (kWh) |
|---|---:|---:|
| Calendar and household | 0.24209 | 0.41380 |
| Add all four history features | **0.15081** | **0.29510** |
| Add history, omit 24-hour mean | 0.15176 | 0.29615 |
| Add history, omit weekly lag | 0.15573 | 0.30344 |

Adding all four history features reduced mean-fold MAE by 37.7% and RMSE by 28.7% relative to the matched calendar-plus-household model. Removing the weekly lag raised mean-fold MAE by 0.00493 kWh, while removing the rolling mean raised it by 0.00095 kWh. The four variants used all 36.3, 47.0, and 57.6 million eligible fit rows in their respective folds and scored the same 28,161,819 validation rows per variant. The per-fold results, grouped errors, and run resource measurements are in `reports/corrected_benchmark/`.

The four forest settings used the same per-fold samples of 710,482, 710,912, and 711,296 fit rows across 5,551, 5,554, and 5,557 training households.

| Maximum depth | Trees | Mean MAE (kWh) | Mean RMSE (kWh) | Fit time across folds |
|---:|---:|---:|---:|---:|
| 8 | 8 | 0.14675 | 0.29074 | 12.9 s |
| 8 | 16 | 0.14655 | 0.29041 | 26.1 s |
| 12 | 8 | 0.14434 | 0.28771 | 17.6 s |
| 12 | 16 | **0.14391** | **0.28689** | 36.3 s |

Depth 12 with 16 trees had the lowest mean-fold MAE and RMSE in this grid. The full tuning run peaked at 1.23 GiB RSS. Each fold’s sampled predictor matrix occupied about 34.1 MB. Fit time excludes data loading and scoring. This experiment changes encoding, sampling, and forest settings together, so its comparison with the original forest does not identify the isolated effect of encoding. Its validation scores are tuning scores.

<!-- pagebreak -->

### Reserved holdout

All three results below use the eligible holdout beginning October 26, 2013, at 21:00 and ending February 28, 2014, at 01:00 (exclusive). The final training window stops seven days before the test begins. It contains 67,146,218 eligible rows and 5,558 households. The holdout contains 15,203,490 eligible rows from 5,197 known households after removing 8,528 unseen-household rows.

| Forecast | MAE (kWh) | RMSE (kWh) | Evidence |
|---|---:|---:|---|
| Previous-hour persistence | 0.19688 | 0.42299 | Independently recomputed from prepared features |
| Original full-history forest | 0.17017 | 0.33391 | Radha’s original notebook and score summary |
| Chronologically encoded forest | 0.17019 | 0.33773 | Radha’s December 3 export, independently checked row by row |

The December 3 run uses the validation-selected depth 12, 16 trees, and seed 4347. The independent refit applied that rule to the final training window, yielding 933,744 earlier calibration rows and 711,424 subsequent fit rows. The row-level audit matched all unique household-hour keys to prepared features and recalculated errors of 0.17018815 MAE and 0.33772620 RMSE kWh. Both agree with Radha’s summary within 0.000004 kWh. The corrected forecast reduces MAE by 13.6% and RMSE by 20.2% versus persistence. Its MAE is close to the recorded original result and its RMSE is 0.00382 kWh higher.

A separate refit of the committed chronological procedure produced 0.17017125 kWh MAE and 0.33772074 kWh RMSE. These differ from Radha’s supplied score summary by about 0.000019 and 0.000009 kWh, respectively. The table gives the rounded scores verified from her saved predictions.

The original holdout export was unavailable for independent row-level replay. The original score remains part of the study record with its encoding limitation. The December 3 result reuses the same reserved cohort after the original score was known. It documents a fixed-configuration follow-up on that same cohort.

<!-- pagebreak -->

### Validation error analysis

The plots use Radha's original full-population grouped validation statistics. Each subgroup pools rows across folds, weighting absolute errors by row count and pooling squared errors before taking the square root. The three displayed models share the same 28,161,819 household-hours. The plots describe differences in error magnitude across hours, seasons, observed demand, and households under the original encoding.

![Figure 6. Full-population validation MAE and RMSE by source-clock hour.](joint_evidence/errors_by_hour.png)

![Figure 7. Full-population validation MAE by season, with evaluation row counts.](joint_evidence/errors_by_season.png)

The forest's hourly MAE ranges from 0.052 kWh at 03:00 to 0.217 kWh at 18:00. Its seasonal MAE is 0.128 kWh in summer, 0.143 in autumn, 0.164 in spring, and 0.191 in winter. Winter covers only 185,050 validation household-hours compared with 6,128,470 in autumn, so seasonal conclusions depend on coverage.

<!-- pagebreak -->

![Figure 8. Full-population validation MAE by observed demand. These bins use actual demand after forecasting.](joint_evidence/errors_by_consumption.png)

![Figure 9. Full-population validation errors across households. Each household has equal representation in the distribution.](joint_evidence/errors_by_household.png)

At 5 kWh and above, the forest has 1.695 kWh MAE versus 2.308 kWh for persistence on 22,406 household-hours. Its mean signed error is −1.557 kWh, indicating underprediction on these large loads. Across the full validation set it improves on previous-hour persistence for 4,708 of 5,450 evaluated households.

The earlier 500-household run used ordinal IDs. Its pilot comparison excludes 602 unseen fold-2 household-hours. The figures above use the full-population evaluation cohorts.

<!-- pagebreak -->

## 7. Team Contributions

| Name | Contribution | Sections Authored / Tasks Completed |
|---|---|---|
| Deeason Sitaula (zmb49) | Data and feature pipeline, EDA, reproducibility, and submission integration | Verified the source, implemented preparation and tests, produced the data and EDA analysis, reproduced cohort and persistence results, integrated the supplementary validation analysis, and verified the December 3 predictions against prepared features. |
| Radha Yadav (nev35) | Benchmark design, model fitting, and held-out evaluation | Defined chronological splits, ran the original benchmarks, built the modeling notebook, performed matched ablations, reconciled validation predictions and group errors, and supplied the December 3 chronological forest holdout summary and prediction export. |
| Both | Joint final report and presentation | Reviewed model comparisons, interpreted the evidence, and prepared the presentation and final submission materials. |

## 8. Next Steps & Mitigation Plan

| Milestone or checkpoint | Owner | Evidence or action |
|---|---|---|
| November 19–29 · Pilot and full-source handoff | Both | Pilot baseline review, expanded EDA, eligible cohort counts, and independent persistence benchmarks. |
| November 30–December 2 · Joint benchmarks and presentation | Both | Original models and ablations, group error analysis, and supplementary one-hot Ridge and chronological forest validation. |
| December 3 · Holdout follow-up | Radha and Deeason | Radha provided the corrected-forest prediction export. Deeason verified the holdout key coverage and metrics. |
| Before the December 4 full-project deadline | Both | Review the evidence and attribution, open the final files, and upload individual copies on Canvas. |

### Mitigation

Verify the UK file by checksum. If the source or hourly task becomes unusable, assess the Australian hourly data or a next-day prediction task. If training exceeds memory, use high-memory Colab or a documented fit sample with unchanged evaluation windows. Leave missing hours unfilled, filter households separately for each split, and preserve compact outputs and code in Git. Keep large prediction exports in the archive or shared storage so both teammates can reproduce the checks.

## 9. References & Links

- [Project repository](https://github.com/deeason7/london-electricity-forecasting-final)
- [OpenSynth / TU Delft hourly electricity dataset](https://huggingface.co/datasets/OpenSynth/TUDelft-Electricity-Consumption-1.0)
- [Greater London Authority / UK Power Networks Low Carbon London data](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d)
- [Scikit-learn lagged-feature forecasting example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html)
- [Breiman, L. (2001), Random Forests](https://doi.org/10.1023/A:1010933404324)

We used Python, NumPy, pandas, PyArrow, Matplotlib, and scikit-learn. The project repository includes the approved proposal, modeling notebook, version pins, and reproduction instructions. It contains the original and follow-up holdout summaries, the December 3 prediction export in checksum-verifiable parts, the cohort audit, independent refit results, and the reproduced persistence scores. The README explains how to create the complete submission ZIP directly from the Git checkout.

## 10. Submission Checklist

- [x] Expanded proposal with instructor feedback integrated.
- [x] Exploratory results with statistical summaries and visualizations.
- [x] Baselines, improved methods, and comparative results.
- [x] Team contribution table and milestones.
- [x] Next steps and mitigation plan.
- [x] Current slides, reproducible code and notebook, and final report PDF prepared.

### AI-use disclosure

We used OpenAI Codex to review the project against the proposal and instructor feedback, rerun tests, and cross-check reported scores against saved evidence. Codex also helped revise portions of the code, report, and slides. The report was revised to distinguish Radha’s original notebook result from the independently verified holdout follow-up.

#### Example requests, paraphrased

1. Act as a peer reviewer and verify the project evidence independently.
2. Run the tests and reproduce the artifacts in a temporary checkout.
3. Compare the reproduced scores with the tables, report, and slides.
