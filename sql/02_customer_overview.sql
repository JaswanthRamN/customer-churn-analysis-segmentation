SELECT COUNT(*) AS customers,
       COUNT(DISTINCT customer_id) AS unique_customers,
       MIN(observation_date) AS first_observation,
       MAX(observation_date) AS last_observation,
       ROUND(AVG(tenure_months), 2) AS average_tenure_months,
       ROUND(AVG(monthly_spend), 2) AS average_monthly_spend
FROM customer_snapshots;

SELECT plan, COUNT(*) AS customers,
       ROUND(AVG(tenure_months), 2) AS average_tenure_months,
       ROUND(AVG(monthly_spend), 2) AS average_monthly_spend,
       ROUND(AVG(monthly_usage), 2) AS average_monthly_usage
FROM customer_snapshots
GROUP BY plan
ORDER BY customers DESC;

WITH bands AS (
    SELECT CASE WHEN tenure_months < 6 THEN '00-05 months'
                WHEN tenure_months < 24 THEN '06-23 months'
                WHEN tenure_months < 60 THEN '24-59 months'
                ELSE '60+ months' END AS band
    FROM customer_snapshots
)
SELECT band, COUNT(*) AS customers FROM bands GROUP BY band ORDER BY band;

WITH bands AS (
    SELECT CASE WHEN monthly_spend < 35 THEN 'Under $35'
                WHEN monthly_spend < 65 THEN '$35 to under $65'
                WHEN monthly_spend < 100 THEN '$65 to under $100'
                ELSE '$100 and up' END AS band,
           monthly_spend
    FROM customer_snapshots
)
SELECT band, COUNT(*) AS customers, ROUND(AVG(monthly_spend), 2) AS average_monthly_spend
FROM bands GROUP BY band ORDER BY MIN(monthly_spend);
