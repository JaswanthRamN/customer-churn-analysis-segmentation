# Customer churn and segmentation findings

## Data quality

The seed-42 dataset contains 2,000 unique customer snapshots. Python validation found zero issues. The SQLite checks returned zero duplicate customer IDs, missing values, invalid ranges or dates, and inconsistent plan categories. Two consecutive CSV loads each produced 2,000 SQLite rows. A separate test confirmed that an invalid replacement preserves the previous load.
