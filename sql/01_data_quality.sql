SELECT 'duplicate_customer_ids' AS issue, COUNT(*) AS issue_count
FROM (SELECT customer_id FROM customer_snapshots GROUP BY customer_id HAVING COUNT(*) > 1)
UNION ALL
SELECT 'missing_values', COUNT(*)
FROM customer_snapshots
WHERE customer_id IS NULL OR TRIM(customer_id) = '' OR observation_date IS NULL
   OR tenure_months IS NULL OR plan IS NULL OR TRIM(plan) = ''
   OR monthly_spend IS NULL OR monthly_usage IS NULL
   OR support_contacts IS NULL OR churn_30d IS NULL
UNION ALL
SELECT 'invalid_ranges_or_dates', COUNT(*)
FROM customer_snapshots
WHERE tenure_months NOT BETWEEN 0 AND 120 OR monthly_spend NOT BETWEEN 0 AND 500
   OR monthly_usage NOT BETWEEN 0 AND 1000 OR support_contacts NOT BETWEEN 0 AND 30
   OR churn_30d NOT IN (0, 1) OR date(observation_date, '+0 days') IS NOT observation_date
UNION ALL
SELECT 'inconsistent_categories', COUNT(*)
FROM customer_snapshots
WHERE plan NOT IN ('Basic', 'Standard', 'Premium');
