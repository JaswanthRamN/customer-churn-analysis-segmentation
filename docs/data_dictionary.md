# Customer snapshot data dictionary

Each customer has one observation on 2025-01-01 in the synthetic dataset. Features describe account activity available by the observation date. The outcome covers the next 30 calendar days, from 2025-01-02 through 2025-01-31 inclusive.

| Field | Type | Role | Definition |
|---|---|---|---|
| `customer_id` | Text | Identifier | Unique synthetic account ID in the form `C000001`. |
| `observation_date` | ISO date | Snapshot metadata | The date on which predictors are recorded. |
| `tenure_months` | Integer | Predictor | Completed months with the service, 0–120. |
| `plan` | Text | Predictor | Plan in effect at observation. Basic, Standard, or Premium. |
| `monthly_spend` | Decimal | Predictor | Monthly charge in USD at observation, 0–500. |
| `monthly_usage` | Decimal | Predictor | Usage units in the 30-day period ending at observation, 0–1000. |
| `support_contacts` | Integer | Predictor | Support contacts in the same observation period, 0–30. |
| `churn_30d` | Integer | Outcome | 1 if the customer churns in the subsequent 30 calendar days, otherwise 0. |

Model inputs are the five predictor fields and features derived from them. Keep the identifier, observation date, and outcome outside feature matrices. Churn is available for stratification and retrospective profiling after the label window closes. The synthetic generator samples future churn probabilities from pre-observation behavior. No future event fields are stored.
