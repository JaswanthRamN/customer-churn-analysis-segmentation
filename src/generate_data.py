"""Generate reproducible customer snapshots and future churn outcomes."""

import argparse
import csv
import math
import random
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_CSV = ROOT / "data/raw/customers.csv"
SAMPLE_CSV = ROOT / "data/raw/sample_customers.csv"
OBSERVATION_DATE = date(2025, 1, 1)
SEED = 42
PLANS = ("Basic", "Standard", "Premium")
FIELDS = (
    "customer_id", "observation_date", "tenure_months", "plan",
    "monthly_spend", "monthly_usage", "support_contacts", "churn_30d",
)
PLAN_SETTINGS = {
    "Basic": (25, 23, 0.35),
    "Standard": (51, 49, 0.0),
    "Premium": (88, 83, -0.30),
}


def generate_customers(count: int = 2000, seed: int = SEED) -> list[dict]:
    if not 1 <= count <= 999_999:
        raise ValueError("Customer count must be between 1 and 999,999.")

    rng = random.Random(seed)
    records = []
    for number in range(1, count + 1):
        plan = rng.choices(PLANS, weights=(0.45, 0.40, 0.15))[0]
        base_spend, base_usage, plan_risk = PLAN_SETTINGS[plan]
        tenure = min(120, int(rng.gammavariate(1.5, 20)))
        engagement = rng.lognormvariate(-0.1, 0.55)
        usage = round(min(1000, max(0, rng.gauss(base_usage * engagement, 8))), 2)
        if rng.random() < 0.035:
            usage = 0.0
        spend = round(max(0, rng.gauss(base_spend + 0.10 * usage, base_spend * 0.10)), 2)
        contacts = min(30, int(rng.expovariate(1 / (1.15 + 0.65 * (engagement < 0.7)))))
        log_odds = (
            -1.45 + plan_risk + 0.85 * (tenure < 6) - 0.014 * tenure
            + 0.70 * (usage < 0.50 * base_usage) + 0.24 * contacts
            + rng.gauss(0, 0.35)
        )
        probability = 1 / (1 + math.exp(-log_odds))
        records.append({
            "customer_id": f"C{number:06d}", "observation_date": OBSERVATION_DATE.isoformat(),
            "tenure_months": tenure, "plan": plan, "monthly_spend": spend,
            "monthly_usage": usage, "support_contacts": contacts,
            "churn_30d": int(rng.random() < probability),
        })
    return records


def representative_sample(rows: list[dict], seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    sample = []
    for plan in PLANS:
        for outcome in (0, 1):
            group = [row for row in rows if row["plan"] == plan and row["churn_30d"] == outcome]
            if group:
                size = min(len(group), max(1, round(36 * len(group) / len(rows))))
                sample.extend(rng.sample(group, size))
    return sorted(sample, key=lambda row: row["customer_id"])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=FULL_CSV)
    parser.add_argument("--sample-output", type=Path)
    args = parser.parse_args()
    rows = generate_customers(args.count, args.seed)
    write_csv(args.output, rows)
    print(f"Wrote {len(rows)} snapshots to {args.output}.")
    if args.sample_output:
        sample = representative_sample(rows, args.seed)
        write_csv(args.sample_output, sample)
        print(f"Wrote {len(sample)} representative snapshots to {args.sample_output}.")


if __name__ == "__main__":
    main()
