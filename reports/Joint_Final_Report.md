# Forecasting next-hour electricity use from London smart meters

**Deeason Sitaula (zmb49)** · Data preparation, EDA, independent baseline and coverage checks, report and slides

**Radha Yadav (nev35)** · Chronological validation, modeling, ablations, held-out evaluation, report and slides

CS 4347 · Fall 2026 · Dr. Jelena Tešić

## Abstract

Forecasting the next hour of household electricity use can help anticipate near-term variation in demand. We compare persistence rules, Ridge regression, and random forests using 84.17 million hourly readings from 5,566 London households. On three expanding chronological folds, the full-history forest led the original benchmark with a mean absolute error (MAE) of 0.14533 kWh, 12.4% lower than previous-hour persistence. Dropping the weekly lag raised MAE by 0.00420 kWh and shortened required history from 168 to 24 hours. Radha's original forest MAE on the reserved holdout was 0.17017 kWh, compared with 0.19688 kWh for independently reproduced persistence. Supplementary validation found a 37.7% MAE reduction from adding history to one-hot household Ridge. A sampled forest with chronological household encoding achieved a mean-fold MAE of 0.14391 kWh.

## Forecasting task

Predict the continuous consumption level *y(t)* in kWh for a household represented in training. The forecast uses readings through *t−1*, including readings observed since model fitting, and calendar information known for *t*. Consumption level is directly interpretable and supports comparison with the previous-hour rule. Absolute change, *y(t) − y(t−1)*, answers a separate question about direction and magnitude. Relative change divides that difference by *y(t−1)* and is undefined on the 413,680 first-fold training rows (1.14% of 36,270,600) with zero previous-hour use. The hourly source has no household geocodes or weather fields. Any weather extension would require aligning the source clock and using only information available at forecast time.

<!-- pagebreak -->

## Proposal commitments and instructor feedback

| Proposal commitment or feedback | Final study design and evidence |
|---|---|
| Clarify the regression target and input scope | Forecast next-hour consumption in kWh using earlier readings and source-clock calendar features. The forecasting task explains the choice of level and the treatment of location and weather. |
| Strengthen EDA and baselines | Quantify daily and seasonal patterns, high loads, household coverage and within-household lag associations. Compare previous-hour, previous-day and previous-week persistence with learned models. |
| Treat household identity as categorical | The original run used training-window household means. Supplementary Ridge uses one-hot effects, and the supplementary forest uses earlier-block household means. The original training-row leakage is documented with that run. |
| Remove validation households absent from training | Apply the known-household rule separately in every fold and the holdout. Report excluded rows by split, including 1,806 in full-population fold 2. |
| Use the full source population | Prepare all 5,566 households and apply identical history and known-household eligibility rules to each model's evaluation. Report sample sizes and any training resource limits separately. |
| Drop weekly lag and 24-hour mean individually | Compare two one-feature drops on identical evaluation rows and report the accuracy, history, runtime, and predictor-storage tradeoffs. |
| Preserve the proposal's chronological design | Use the 55%, 65%, and 75% training cutoffs with seven-day gaps. Select models on validation before scoring the final 15% of the timeline. |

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

The three validation folds use expanding training windows starting November 23, 2011, 09:00. Training and evaluation end times are exclusive. Each evaluation starts seven days after its training cutoff. Each split requires complete history and a household with eligible training rows for that split. The final fit and third validation fold end seven days before the holdout begins. The holdout includes the last source hour.

| Split | Train end | Evaluation start | Evaluation end | Known rows | Unseen rows |
|---|---|---|---|---:|---:|
| Fold 1 | Feb 20, 14:00 | Feb 27, 14:00 | May 14, 08:00 | 9,824,544 | 3,742 |
| Fold 2 | May 14, 08:00 | May 21, 08:00 | Aug 5, 02:00 | 9,691,579 | 1,806 |
| Fold 3 | Aug 5, 02:00 | Aug 12, 02:00 | Oct 19, 21:00 | 8,645,696 | 531 |
| Holdout | Oct 19, 21:00 | Oct 26, 21:00 | Feb 28, 2014, 01:00 | 15,203,490 | 8,528 |

Cutoffs are in 2013 unless a year is shown and use the timezone-naive source clock. The full eligible training cohorts contain 36,270,600, 47,016,649, and 57,611,544 rows in folds 1–3, respectively. The final training cohort contains 67,146,218 rows.

<!-- pagebreak -->

## Original benchmark and its limitations

The original Colab run fitted Ridge with training-fitted scaling and α = 1. The forest could learn nonlinear splits and interactions among calendar and history inputs. It used 100 trees, depth 10, minimum leaf size 20, and seed 4347. These settings were held fixed across variants. Model selection compared model families and history features at those settings.

The original notebook replaces household ID with its training-window target mean. For training rows the mean includes each row's own response and later responses within the fold, introducing target leakage. The magnitude of the resulting bias is unknown. Validation and test rows use the corresponding training-window mappings. The notebook's full-dataset fallback mean is unused for the scored known-household cohorts.

Every Ridge variant in the original full-population notebook uses some consumption history. In the preliminary 500-household run with ordinal IDs, calendar and household predictors gave 0.29019 kWh mean-fold MAE and adding history gave 0.15222 kWh. The historical scores below document the original run and its evidence.

### Original validation results

The persistence rules forecast *y(t−1)*, *y(t−24)*, or *y(t−168)*. Deeason independently recomputed mean absolute error (MAE) and root mean squared error (RMSE) from the feature shards on 28,161,819 shared validation household-hours. All nine score pairs matched the run CSV within 0.000005 kWh. Radha's saved-prediction reconciliation covers nine configurations across three folds. Its committed score and subgroup tables reconcile to the run CSV, with a maximum score difference below 0.000005 kWh. Repeating the learned-model row checks independently requires the three original validation Parquets.

![Figure 4. Independently recomputed persistence scores on the full known-household validation cohorts.](joint_evidence/full_population_persistence.png)

<!-- pagebreak -->

### Original model comparison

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

### Original matched ablations and resource tradeoffs

Each experiment drops one history feature while holding eligibility, rows, encoding, and forest settings fixed. Error deltas use Radha's reconciled fold scores. The timer covers forest fit, prediction, scoring, and prediction logging. Feature assembly and Parquet writes are outside that timer.

| Forest input | Δ mean MAE (kWh) | Δ mean RMSE (kWh) | Logged time across folds | Lookback |
|---|---:|---:|---:|---:|
| Full history | — | — | 17,198 s | 168 h |
| Omit 24h mean | +0.00106 | +0.00174 | 15,719 s | 168 h |
| Omit weekly lag | +0.00420 | +0.00539 | 15,961 s | 24 h |

Dropping the rolling mean had the smaller accuracy penalty and reduced logged runtime by 8.6%. Dropping the weekly lag reduced logged runtime by 7.2% and shortens the raw-history requirement to 24 hours. Each drop removes one of 12 float32 predictor columns, saving an estimated 184–265 MB across the train and validation design matrices in a fold. This covers the predictor array payload. Data frames, tree objects, and other allocations contribute to total memory. The notebook used a 25 GB Colab High-RAM runtime and did not measure peak RAM.

If eligibility were recomputed for the reduced feature sets, dropping only the weekly lag would add 799,488 first-fold training rows (37,070,088 total). Dropping only the rolling mean would add 88 (36,270,688 total). These counts describe potential cohorts. The matched accuracy and timing comparisons used 36,270,600 first-fold training rows for every configuration.

<!-- pagebreak -->

### Original held-out evaluation

Radha selected the full-history forest by lowest mean-fold validation MAE. The notebook records fitting on 67,146,218 rows before October 19, 2013, 21:00, and scoring the holdout beginning October 26, 2013, 21:00. Deeason independently reconstructed 5,558 training households and 5,197 known holdout households from the feature shards and computed previous-hour persistence. The original forest summary reports the scores and row counts below. The row counts agree with the independent reconstruction. The original forest prediction export was unavailable for a household-hour audit.

| Held-out result | Previous hour, verified | Random forest, reported |
|---|---:|---:|
| MAE (kWh) | 0.19688 | **0.17017** |
| RMSE (kWh) | 0.42299 | **0.33391** |
| Known evaluation rows | 15,203,490 | 15,203,490 |
| Unseen household rows filtered | 8,528 | 8,528 |

Using the reported forest scores, the comparison implies 13.6% lower MAE and 21.1% lower RMSE than persistence. The reported forest holdout MAE was 0.02484 kWh above mean-fold validation MAE. The October–February holdout covers a different mix of months. This comparison does not quantify how much seasonality contributed to the increase.

<!-- pagebreak -->

### Original full-population error analysis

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

## Supplementary validation with categorical household features

We tested categorical household representations that keep the training row's consumption outside its predictors. All runs score the same three complete known-household validation cohorts as the main study. The original selected forest and its held-out evaluation remain the main study record.

Ridge fits a penalized one-hot household coefficient with an unpenalized global intercept and α = 1. Calendar and history inputs are standardized from the training window. Batch cross-products make it possible to fit on every eligible training observation without materializing a dense one-hot matrix. The calendar-plus-household baseline isolates the gain from all four history features. Two other fits drop weekly lag and the 24-hour mean individually on the same rows.

| Ridge inputs | Mean MAE (kWh) | Mean RMSE (kWh) |
|---|---:|---:|
| Calendar and household | 0.24209 | 0.41380 |
| Add all four history features | **0.15081** | **0.29510** |
| Add history, omit 24-hour mean | 0.15176 | 0.29615 |
| Add history, omit weekly lag | 0.15573 | 0.30344 |

Adding all four history features reduced mean-fold MAE by 37.7% and RMSE by 28.7% relative to the matched calendar-plus-household model. Removing the weekly lag raised mean-fold MAE by 0.00493 kWh, while removing the rolling mean raised it by 0.00095 kWh. The four variants used all 36.3, 47.0, and 57.6 million eligible fit rows in their respective folds and scored the same 28,161,819 validation rows per variant. The per-fold results, grouped errors, and run resource measurements are in `reports/corrected_benchmark/`.

<!-- pagebreak -->

## Supplementary forest tuning with chronological encoding

For each training household, the first 168 eligible readings or half its eligible readings, whichever is smaller, supply a fixed household mean. The fit samples up to 128 subsequent readings per household without replacement (seed 4347). A household with only one eligible training row uses a fixed zero prior. This keeps sampled training targets out of their own encoding. The smaller forest follows the proposal's reproducible training-sample option on the 8 GB laptop. Each configuration uses all four history features, a minimum leaf size of 20, and the same full validation cohorts. The sample sizes were 710,482, 710,912, and 711,296 rows across 5,551, 5,554, and 5,557 training households, respectively.

| Maximum depth | Trees | Mean MAE (kWh) | Mean RMSE (kWh) | Fit time across folds |
|---:|---:|---:|---:|---:|
| 8 | 8 | 0.14675 | 0.29074 | 12.9 s |
| 8 | 16 | 0.14655 | 0.29041 | 26.1 s |
| 12 | 8 | 0.14434 | 0.28771 | 17.6 s |
| 12 | 16 | **0.14391** | **0.28689** | 36.3 s |

Depth 12 and 16 trees gave the lowest mean-fold MAE and RMSE. Peak process resident memory was 1.23 GiB for the full supplementary run. Each sampled training predictor matrix occupied about 34.1 MB. The fit timer excludes data loading and scoring. This experiment changes the household encoding, training sample, and forest settings together, so it does not isolate the effect of encoding on the original scores. The supplementary experiments used validation only.

<!-- pagebreak -->

## Conclusion

The previous hour is a strong baseline. Consumption history improved the one-hot Ridge forecast across every fold, and the weekly lag mattered more than the 24-hour average in both sets of matched ablations. The supplementary forest beat previous-hour persistence on the same validation cohorts using only earlier readings for household encoding. Large loads remained harder to predict in the original error analysis. The original forest's held-out MAE was 13.6% lower than independently reproduced persistence on the aggregate comparison.

## Team contributions and milestones

| Team member | Contributions and deliverables |
|---|---|
| Deeason Sitaula (zmb49) | Source audit, cleaning, features, preparation tests, expanded EDA, eligibility and persistence checks, preliminary prediction audit, independent holdout persistence reconstruction, and joint report and presentation assembly. |
| Radha Yadav (nev35) | Chronological validation design, baseline and learned-model runs, final notebook and score summaries, feature ablations, model selection and held-out evaluation, validation prediction reconciliation (27 model-fold combinations), validation error analysis, and joint report and presentation assembly. |

| Checkpoint | Owner | Evidence or deliverable |
|---|---|---|
| November 19–23 | Both | The 500-household pilot and independent review established the initial baselines and surfaced fold 2 household eligibility. |
| November 29 | Deeason | Expanded EDA, full-source eligibility counts, and independent persistence benchmarks supplied the evidence for the final comparisons. |
| November 30 | Both | Integrated the full-population report, model notebook, validation reconciliation, and presentation. |
| December 1 | Both | Published the condensed 10-slide presentation in the final code repository. |
| December 2 | Final verification | Published the 16-page companion presentation and completed the one-hot Ridge and chronological forest validation runs. |
| Before Canvas upload | Both | Review the same report PDF, presentation, and code package, then submit individual copies of the required files. |

<!-- pagebreak -->

## Mitigation plan

| Risk | Mitigation |
|---|---|
| Source unavailable or hourly history inadequate | Verify the UK file by checksum. The proposal identifies Australian hourly data and a next-day prediction task as fallbacks. |
| Model exceeds memory | Use high-memory Colab or a documented fit sample. Keep the full eligible chronological evaluation cohorts. |
| Data quality or leakage | Leave missing hours unfilled, remove conflicting readings, and define known households from each training window. Select on validation before scoring the holdout. |
| Teammate or exports unavailable | Retain the code and compact evidence in GitHub. Keep large prediction exports in shared storage. |

## References and reproducibility

- The public project repository is at https://github.com/deeason7/london-electricity-forecasting-final.
- [Approved project proposal](../docs/Approved_Project_Proposal.pdf).
- [OpenSynth / TU Delft hourly electricity dataset](https://huggingface.co/datasets/OpenSynth/TUDelft-Electricity-Consumption-1.0) and [Greater London Authority / UK Power Networks Low Carbon London source](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d).
- [Scikit-learn lagged-feature forecasting example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) and [Breiman (2001), Random Forests](https://doi.org/10.1023/A:1010933404324).
- The workflow uses Python, NumPy, pandas, PyArrow, Matplotlib, and scikit-learn. The [project README](../README.md) links package versions, modeling code, and the original and supplementary score evidence.
