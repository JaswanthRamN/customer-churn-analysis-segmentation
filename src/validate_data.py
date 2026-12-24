"""Validate customer snapshot fields before creating a local database."""

import argparse
import csv
import re
from collections import Counter
from datetime import date
from pathlib import Path

from src.generate_data import FIELDS, FULL_CSV, PLANS

RANGES = {
    "tenure_months": (int, 120), "monthly_spend": (float, 500),
    "monthly_usage": (float, 1000), "support_contacts": (int, 30),
    "churn_30d": (int, 1),
}


def read_records(path: Path, *, require_outcome: bool = True) -> list[dict]:
    fields = FIELDS if require_outcome else FIELDS[:-1]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(fields):
            raise ValueError(f"Expected CSV columns in this order: {', '.join(fields)}.")
        records = list(reader)
    if not records:
        raise ValueError("The CSV contains no customer snapshots.")
    return records


def validate_records(records: list[dict], *, require_outcome: bool = True) -> list[str]:
    fields = FIELDS if require_outcome else FIELDS[:-1]
    issues = []
    seen = set()
    for number, row in enumerate(records, start=2):
        prefix = f"Row {number}"
        missing = {
            field for field in fields
            if row.get(field) is None or not str(row[field]).strip()
        }
        if missing:
            issues.append(f"{prefix}: missing values in {', '.join(sorted(missing))}.")
        if set(row) - set(fields):
            issues.append(f"{prefix}: unexpected columns.")
        identifier = row.get("customer_id")
        if identifier not in (None, ""):
            if not re.fullmatch(r"C[0-9]{6}", str(identifier)):
                issues.append(f"{prefix}: invalid customer ID.")
            if identifier in seen:
                issues.append(f"{prefix}: duplicate customer ID {identifier}.")
            seen.add(identifier)
        if "observation_date" not in missing:
            value = str(row["observation_date"])
            try:
                if date.fromisoformat(value).isoformat() != value:
                    raise ValueError
            except ValueError:
                issues.append(f"{prefix}: invalid ISO observation date.")
        if "plan" not in missing and row["plan"] not in PLANS:
            issues.append(f"{prefix}: unexpected plan category.")
        for field, (cast, maximum) in RANGES.items():
            if field not in fields or field in missing:
                continue
            try:
                value = cast(str(row[field]))
                if not 0 <= value <= maximum:
                    raise ValueError
            except ValueError:
                issues.append(f"{prefix}: {field} must be a {cast.__name__} in [0, {maximum}].")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FULL_CSV)
    args = parser.parse_args()
    records = read_records(args.input)
    issues = validate_records(records)
    print(f"{len(records):,} snapshots checked, {len(issues):,} issues.")
    if issues:
        parser.exit(status=1, message="\n".join(issues) + "\n")
    print("Plan counts:", dict(Counter(row["plan"] for row in records)))
    print("Outcome counts:", dict(Counter(row["churn_30d"] for row in records)))


if __name__ == "__main__":
    main()
