SELECT customer_id, tenure_months, monthly_spend, monthly_usage, support_contacts, plan,
       CASE WHEN tenure_months < 6 THEN '00-05 months'
            WHEN tenure_months < 24 THEN '06-23 months'
            WHEN tenure_months < 60 THEN '24-59 months'
            ELSE '60+ months' END AS tenure_band,
       monthly_spend / NULLIF(monthly_usage, 0) AS spend_per_usage_unit,
       10.0 * support_contacts / NULLIF(monthly_usage, 0) AS contacts_per_10_usage_units
FROM customer_snapshots
ORDER BY customer_id;
