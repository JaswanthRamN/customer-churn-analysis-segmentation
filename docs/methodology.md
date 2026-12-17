# Methodology

## Observation and outcome

The generator creates one snapshot per synthetic customer on 2025-01-01 and samples a binary outcome for the following 30 days. Plan, tenure, engagement, and support activity influence the simulated churn probability. Group comparisons describe the simulated dataset and do not estimate causal effects or real customer churn.

## Data preparation

Use a seed-42 stratified 75/25 row split. Each customer appears once, so the train and holdout customer IDs are disjoint. Clean predictor types and bounds with fixed rules before splitting. Map unexpected plan values to `Unknown` and invalid or missing numeric values to missing. Fit median imputation, scaling and plan encoding on training predictors only. Apply those fitted transformations to holdout. The identifier, observation date and outcome stay outside predictor matrices.

## Segmentation

Use tenure, monthly spend, monthly usage, and support contacts. Exclude plan, identifier, observation date, churn, and engineered usage ratios. This keeps the model focused on comparable behavioral measures and avoids weighting usage twice. Fit median imputation and standardization on the training split. Use K-Means with seed 42 and 20 initializations per candidate. Compare 2–6 clusters and choose the highest training silhouette, breaking ties in favor of fewer clusters. Inertia is recorded alongside silhouette because inertia decreases as clusters are added.

Label each segment using its two largest standardized training-profile contrasts. Report observed 30-day churn for training profiles after assigning clusters. Apply the fitted pipeline directly to holdout and use training-fitted PCA for visual inspection. For validation, refit the selected model with the same seed and compare assignments. Report the adjusted Rand index for the nearest feasible lower and higher cluster counts using holdout assignments. The index is invariant to cluster numbering and measures agreement across models.
