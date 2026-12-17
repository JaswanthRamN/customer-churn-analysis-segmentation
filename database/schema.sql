CREATE TABLE IF NOT EXISTS customer_snapshots (
    customer_id TEXT PRIMARY KEY NOT NULL
        CHECK (customer_id GLOB 'C[0-9][0-9][0-9][0-9][0-9][0-9]'),
    observation_date TEXT NOT NULL
        CHECK (date(observation_date, '+0 days') IS observation_date),
    tenure_months INTEGER NOT NULL CHECK (tenure_months BETWEEN 0 AND 120),
    plan TEXT NOT NULL CHECK (plan IN ('Basic', 'Standard', 'Premium')),
    monthly_spend REAL NOT NULL CHECK (monthly_spend BETWEEN 0 AND 500),
    monthly_usage REAL NOT NULL CHECK (monthly_usage BETWEEN 0 AND 1000),
    support_contacts INTEGER NOT NULL CHECK (support_contacts BETWEEN 0 AND 30),
    churn_30d INTEGER NOT NULL CHECK (churn_30d IN (0, 1))
) STRICT;
