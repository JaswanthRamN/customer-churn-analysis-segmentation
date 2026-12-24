# Customer churn analysis and segmentation

This project uses synthetic customer snapshots to describe 30-day churn and group customers by pre-observation behavior. See the [data dictionary](docs/data_dictionary.md), [methodology](docs/methodology.md), and [findings](reports/findings.md).

## Run locally

Run from the repository root with Python 3.13 or 3.14.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m src.generate_data
& $py -m src.validate_data
& $py -m src.load_data
& $py -m src.preprocess
& $py -m src.features --verify-database
& $py -m src.reporting
& $py -m src.segmentation --figures --export
& $py -m pytest -q
```

Open the first two notebooks in JupyterLab after generating and loading the data.

```powershell
& $py -m jupyter lab
```

[The sample CSV](data/raw/sample_customers.csv) is versioned alongside the SQL, figures, and [synthetic segment assignments](reports/customer_segments.csv). Rerun the generator with `--sample-output data/raw/sample_customers.csv` to refresh the sample. The full raw CSV, SQLite database, transformed tables, diagnostic CSVs, and fitted pipeline under `models/` stay local.


## Score new customers locally

Train and save the fitted random forest pipeline with `python -m src.train_model` if the local model artifact is missing. Load only a trusted local joblib artifact. Score a CSV with:

    python -m src.predict --input new_customers.csv --output data/processed/new_risk_scores.csv

Use the header below in this order. Each customer ID must be unique within the CSV. Use ISO dates and the field ranges and plan categories from the data dictionary. Supply predictors and snapshot metadata only.

    customer_id,observation_date,tenure_months,plan,monthly_spend,monthly_usage,support_contacts

The output contains the customer ID, observation date, churn probability and risk band. The cutoffs are 0.15 for Medium and 0.20 for High. See [sample risk scores](reports/churn_risk_scores.csv) generated from 24 fresh synthetic rows using seed 2020 and IDs C900001 through C900024.
