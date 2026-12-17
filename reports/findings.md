# Customer churn and segmentation findings

## Data quality

The seed-42 dataset contains 2,000 unique customer snapshots. Python validation found zero issues. The SQLite checks returned zero duplicate customer IDs, missing values, invalid ranges or dates, and inconsistent plan categories. Two consecutive CSV loads each produced 2,000 SQLite rows. A separate test confirmed that an invalid replacement preserves the previous load.

## Training exploration

Among 1,500 training customers, 23.9% churned. Observed churn was 38.2% for customers with at least three support contacts and 20.0% for customers with none. It was 51.1% for the shortest tenure group and 13.8% for customers with at least 60 months of tenure. These associations describe the synthetic data.

[Behavior distributions](figures/customer_behavior.png) and [grouped churn rates](figures/churn_by_customer_group.png).
