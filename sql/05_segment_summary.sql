SELECT a.segment, a.segment_label, COUNT(*) AS customers,
       AVG(s.monthly_spend) AS mean_monthly_spend,
       AVG(s.monthly_usage) AS mean_monthly_usage,
       AVG(s.tenure_months) AS mean_tenure_months,
       AVG(s.support_contacts) AS mean_support_contacts,
       1.0 * SUM(s.churn_30d) / NULLIF(COUNT(*), 0) AS training_churn_rate
FROM segment_assignments AS a
JOIN customer_snapshots AS s USING (customer_id)
GROUP BY a.segment, a.segment_label
ORDER BY a.segment;
