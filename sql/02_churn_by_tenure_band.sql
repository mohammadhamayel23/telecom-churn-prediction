-- Churn rate by tenure band, to see how early customers leave.
WITH banded AS (
    SELECT
        CASE
            WHEN tenure <= 12 THEN '0-12 months'
            WHEN tenure <= 24 THEN '13-24 months'
            WHEN tenure <= 48 THEN '25-48 months'
            ELSE '49+ months'
        END AS tenure_band,
        CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END AS churned
    FROM telco
)
SELECT
    tenure_band,
    COUNT(*)                         AS customers,
    SUM(churned)                     AS churned,
    ROUND(100.0 * AVG(churned), 1)   AS churn_rate_pct
FROM banded
GROUP BY tenure_band
ORDER BY MIN(CASE tenure_band
                 WHEN '0-12 months'  THEN 1
                 WHEN '13-24 months' THEN 2
                 WHEN '25-48 months' THEN 3
                 ELSE 4 END);
