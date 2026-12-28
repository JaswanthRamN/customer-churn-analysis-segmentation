SELECT segment, segment_label, COUNT(*) AS customers,
       SUM(CASE WHEN risk_band = 'High' THEN 1 ELSE 0 END) AS high_risk_customers,
       1.0 * SUM(CASE WHEN risk_band = 'High' THEN 1 ELSE 0 END) / COUNT(*) AS high_risk_share,
       SUM(monthly_spend) AS total_monthly_spend,
       SUM(CASE WHEN risk_band = 'High' THEN monthly_spend ELSE 0 END)
           AS high_risk_monthly_spend
FROM segment_risk
GROUP BY segment, segment_label
ORDER BY segment;
