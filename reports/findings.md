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
