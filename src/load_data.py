"""Replace the local SQLite customer snapshot with a validated CSV load."""

import argparse
import csv
import sqlite3
from contextlib import closing
from pathlib import Path

from src.generate_data import FIELDS, FULL_CSV, ROOT

DATABASE = ROOT / "database/customers.sqlite"
SCHEMA = ROOT / "database/schema.sql"


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"Expected CSV columns in this order: {', '.join(FIELDS)}.")
        records = list(reader)
    if not records:
        raise ValueError("The CSV contains no customer snapshots.")
    return records


def load_customers(input_path: Path = FULL_CSV, database: Path = DATABASE) -> int:
    records = read_records(input_path)
    parameters = ", ".join(f":{name}" for name in FIELDS)
    columns = ", ".join(FIELDS)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection:
        connection.executescript(SCHEMA.read_text(encoding="utf-8"))
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("DELETE FROM customer_snapshots")
            connection.executemany(
                f"INSERT INTO customer_snapshots ({columns}) VALUES ({parameters})", records
            )
            count = connection.execute("SELECT COUNT(*) FROM customer_snapshots").fetchone()[0]
            if count != len(records):
                raise RuntimeError(f"Source had {len(records)} rows but SQLite has {count}.")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FULL_CSV)
    parser.add_argument("--database", type=Path, default=DATABASE)
    args = parser.parse_args()
    count = load_customers(args.input, args.database)
    with closing(sqlite3.connect(args.database)) as connection:
        plans = connection.execute(
            "SELECT plan, COUNT(*) FROM customer_snapshots GROUP BY plan ORDER BY plan"
        ).fetchall()
    print(f"CSV rows: {count:,}. SQLite rows: {count:,}.")
    print("Rows by plan:", dict(plans))


if __name__ == "__main__":
    main()
