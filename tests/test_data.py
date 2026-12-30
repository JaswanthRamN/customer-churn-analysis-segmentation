import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from src.generate_data import SAMPLE_CSV, generate_customers, write_csv
from src.load_data import load_customers
from src.validate_data import read_records, validate_records


class DataTests(unittest.TestCase):
    def test_sample_is_valid_and_generator_is_reproducible(self):
        self.assertEqual(validate_records(read_records(SAMPLE_CSV)), [])
        rows = generate_customers(40)
        self.assertEqual(rows, generate_customers(40))
        self.assertEqual(len({row["customer_id"] for row in rows}), len(rows))

    def test_invalid_rows_are_reported(self):
        row = generate_customers(1)[0]
        invalid = row | {
            "monthly_spend": "NaN", "plan": "Other", "support_contacts": 31,
            "observation_date": "2025-02-30", "monthly_usage": "",
        }
        issues = "\n".join(validate_records([row, invalid]))
        for message in ("duplicate", "monthly_spend", "plan", "support_contacts",
                        "observation date", "monthly_usage"):
            self.assertIn(message, issues)

    def test_load_is_repeatable_and_rejects_invalid_replacement(self):
        rows = generate_customers(8)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            source, database = path / "valid.csv", path / "customers.sqlite"
            write_csv(source, rows)
            for _ in range(2):
                self.assertEqual(load_customers(source, database), len(rows))
            write_csv(source, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_customers(source, database)
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM customer_snapshots").fetchone()[0],
                    len(rows),
                )



    def test_scoring_csv_rejects_wrong_header_and_ragged_rows(self):
        from src.generate_data import FIELDS

        header = ",".join(FIELDS[:-1])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scoring.csv"
            path.write_text(",".join(FIELDS) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Expected CSV columns"):
                read_records(path, require_outcome=False)
            path.write_text(
                header + "\nC000001,2025-01-01,3,Basic,25,10\n"
                "C000002,2025-01-01,3,Basic,25,10,0,extra\n",
                encoding="utf-8",
            )
            issues = validate_records(read_records(path, require_outcome=False), require_outcome=False)
            self.assertIn("Row 2: missing values in support_contacts.", issues)
            self.assertIn("Row 3: unexpected columns.", issues)
