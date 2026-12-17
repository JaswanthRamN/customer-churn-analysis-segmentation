# Methodology

## Observation and outcome

The generator creates one snapshot per synthetic customer on 2025-01-01 and samples a binary outcome for the following 30 days. Plan, tenure, engagement, and support activity influence the simulated churn probability. Group comparisons describe the simulated dataset and do not estimate causal effects or real customer churn.

## Data preparation

Use a seed-42 stratified 75/25 row split. Each customer appears once, so the train and holdout customer IDs are disjoint. Clean predictor types and bounds with fixed rules before splitting. Map unexpected plan values to `Unknown` and invalid or missing numeric values to missing. Fit median imputation, scaling and plan encoding on training predictors only. Apply those fitted transformations to holdout. The identifier, observation date and outcome stay outside predictor matrices.
