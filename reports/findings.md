# Customer churn and segmentation findings

## Data quality

The seed-42 dataset contains 2,000 unique customer snapshots. Python validation found zero issues. The SQLite checks returned zero duplicate customer IDs, missing values, invalid ranges or dates, and inconsistent plan categories. Two consecutive CSV loads each produced 2,000 SQLite rows. A separate test confirmed that an invalid replacement preserves the previous load.

## Training exploration

Among 1,500 training customers, 23.9% churned. Observed churn was 38.2% for customers with at least three support contacts and 20.0% for customers with none. It was 51.1% for the shortest tenure group and 13.8% for customers with at least 60 months of tenure. These associations describe the synthetic data.

[Behavior distributions](figures/customer_behavior.png) and [grouped churn rates](figures/churn_by_customer_group.png).

## Segmentation

Selected 3 clusters with the highest training silhouette (0.323). Inertia decreased as clusters were added, so silhouette guided the selection.

| Clusters | Training inertia | Training silhouette | Smallest training cluster |
|---:|---:|---:|---:|
| 2 | 4,395.0 | 0.306 | 413 |
| 3 | 3,538.5 | 0.323 | 137 |
| 4 | 2,745.6 | 0.315 | 129 |
| 5 | 2,335.9 | 0.280 | 127 |
| 6 | 2,124.4 | 0.281 | 86 |

| Segment | Training | Holdout | Mean spend | Mean usage | Mean tenure | Mean support contacts | Training churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lower spend / lower usage | 985 | 331 | $37.88 | 27.4 | 31.7 | 0.52 | 23.4% |
| Higher spend / higher usage | 378 | 120 | $76.59 | 85.5 | 26.5 | 0.69 | 19.3% |
| More support contacts / lower usage | 137 | 49 | $43.62 | 29.7 | 31.0 | 4.38 | 40.1% |

The first two principal components explain 66.3% of training variance. In the projection, the lower-spend and more-support segments overlap on the left around PC2 values of 0.5 to 1.5. The higher-spend segment extends farther right, with overlap near PC1 values of 0.5 to 1.5. The model uses all four behavior measures.

[Segment behavior](figures/segment_behavior.png) and [PCA projection](figures/segment_pca.png).

The fixed-seed refit reproduced assignments for both splits. Compared with the selected model, holdout adjusted Rand agreement was 0.734 for 2 clusters and 0.573 for 4 clusters. These values describe how assignments change when the cluster count changes.


## Churn model comparison

Compared logistic regression with a random forest of 100 trees, maximum depth 5 and minimum leaf size 10. Both used the same five seed-42 stratified training folds and the same five pre-observation predictors. Preprocessing was fitted inside each fold. The holdout was reserved for later evaluation.

| Model | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 0.4450 | 0.0445 | 0.0807 | 0.6397 |
| Random forest | 0.6540 | 0.0895 | 0.1564 | 0.6731 |

These are fold means. Precision, recall and F1 use the default classification threshold.

Select the shallow random forest for risk ranking. Logistic regression is simpler, but the shallow forest improved all four metrics and roughly doubled recall and F1 without a larger model search. Even the forest misses about 91% of churners at the default threshold, so these results support ranking for further evaluation rather than using the default threshold for alerts.


## Churn decision threshold and risk bands

The selected shallow forest generated one out-of-fold churn score for each of the 1,500 training customers. Each score came from a model and preprocessing pipeline fitted on the other four stratified folds. Run the comparison with `python -m src.evaluate_model`. The holdout was left untouched.

| Threshold | Flagged | Precision | Recall | F2 |
|---:|---:|---:|---:|---:|
| 0.20 | 835 | 0.321 | 0.749 | 0.591 |
| 0.25 | 487 | 0.368 | 0.500 | 0.466 |
| 0.30 | 332 | 0.416 | 0.385 | 0.391 |
| 0.35 | 225 | 0.440 | 0.277 | 0.299 |
| 0.40 | 137 | 0.511 | 0.196 | 0.223 |
| 0.50 | 48 | 0.667 | 0.089 | 0.108 |

Choose 0.20. It maximized F2 among the tested thresholds with at least 30% precision. F2 weights recall more heavily than precision. The 30% floor is an exploratory choice above the 23.9% training churn rate. Moving to 0.25 would flag 348 fewer customers and raise precision to 36.8%, while reducing recall to 50.0%. At 0.20, the model flags 55.7% of training customers.

| Band | Predicted score | Training customers | Observed training churn |
|---|---|---:|---:|
| Low | Below 0.15 | 264 | 10.6% |
| Medium | At least 0.15 and below 0.20 | 401 | 15.5% |
| High | At least 0.20 | 835 | 32.1% |

The 0.15 cut separates the lower-scoring group for reporting. The bands are relative risk groupings. The table describes out-of-fold training results used for threshold selection. Final performance will be measured on the holdout.


## Final holdout evaluation

Evaluated the saved shallow random forest once on the reserved 500-customer holdout. The 0.20 threshold was fixed using out-of-fold training predictions before reading the holdout. No refitting or threshold adjustment used holdout outcomes.

| Actual outcome | Predicted stayed | Predicted churn |
|---|---:|---:|
| Stayed | 186 | 195 |
| Churned | 23 | 96 |

| Metric | Holdout result |
|---|---:|
| Precision | 0.3299 |
| Recall | 0.8067 |
| F1 | 0.4683 |
| ROC AUC | 0.7105 |
| Average precision | 0.4324 |

At 0.20, the model caught 96 of 119 churners and flagged 291 of 500 customers. Of those flagged, 195 stayed. The holdout churn prevalence was 23.8%, which is the reference line on the precision–recall curve.

See the [confusion matrix, ROC curve, and precision–recall curve](figures/churn_holdout_evaluation.png). The evaluation command is `python -m src.evaluate_model --final-holdout`.

The training and holdout customers come from the same simulator and observation date. Simulated churn depends on generator-defined relationships. These results measure performance within that simulation. Score calibration, changes over time, and performance on real customers remain untested.


## Segment and churn risk integration

Run `python -m src.integrate_risk` after training and exporting segments. The command scores the full synthetic cohort using pre-observation fields, then verifies that each of the 2,000 customer IDs occurs exactly once in each input. It saves the joined records and summary under `data/processed/`. Pandas and SQLite produced the same totals.

| Segment | Customers | High risk | High-risk share | Total monthly spend | High-risk monthly spend |
|---|---:|---:|---:|---:|---:|
| Lower spend / lower usage | 1,316 | 820 | 62.3% | $49,494.99 | $27,883.64 |
| Higher spend / higher usage | 498 | 157 | 31.5% | $38,869.53 | $12,672.94 |
| More support contacts / lower usage | 186 | 182 | 97.8% | $7,745.12 | $7,532.38 |

High risk means an estimated churn score of at least 0.20. These are model estimates, and the cohort includes training customers. The counts are for segment reporting, not model evaluation or observed churn. High-risk spending is the current monthly spend of flagged customers, not expected revenue loss.
