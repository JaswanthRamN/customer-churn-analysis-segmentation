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
