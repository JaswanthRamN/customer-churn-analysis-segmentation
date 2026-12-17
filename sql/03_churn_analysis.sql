WITH bands AS (
    SELECT plan, churn_30d,
           CASE WHEN tenure_months < 6 THEN '00-05 months'
                WHEN tenure_months < 24 THEN '06-23 months'
                WHEN tenure_months < 60 THEN '24-59 months'
                ELSE '60+ months' END AS tenure,
           CASE WHEN monthly_usage < 20 THEN 'Under 20'
                WHEN monthly_usage < 60 THEN '20 to under 60'
                ELSE '60 and up' END AS usage,
           CASE WHEN support_contacts = 0 THEN '0'
                WHEN support_contacts < 3 THEN '1-2'
                ELSE '3+' END AS contacts
    FROM customer_snapshots
),
groups AS (
    SELECT 'Plan' AS dimension, plan AS customer_group, churn_30d FROM bands
    UNION ALL SELECT 'Tenure', tenure, churn_30d FROM bands
    UNION ALL SELECT 'Usage', usage, churn_30d FROM bands
    UNION ALL SELECT 'Support contacts', contacts, churn_30d FROM bands
)
SELECT dimension, customer_group, COUNT(*) AS customers, SUM(churn_30d) AS churned,
       1.0 * SUM(churn_30d) / NULLIF(COUNT(*), 0) AS churn_rate
FROM groups
GROUP BY dimension, customer_group
ORDER BY dimension, churn_rate DESC, customer_group;
