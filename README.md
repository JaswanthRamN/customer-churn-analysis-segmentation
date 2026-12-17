# Customer churn analysis and segmentation

This project studies 30-day churn and groups synthetic customers by behavior. See the [data dictionary](docs/data_dictionary.md) for the snapshot and outcome definitions.

## Local setup

Run from the repository root with Python 3.13 or 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The virtual environment, full dataset, local SQLite database, processed tables, and fitted models are stored locally. The small sample CSV is the versioned dataset example.
