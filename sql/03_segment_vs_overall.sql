-- Compare each contract and payment method segment with the overall churn
-- rate, and rank segments with a window function.
WITH overall AS (
    SELECT AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) AS overall_rate
    FROM telco
),
segments AS (
    SELECT
        Contract,
        PaymentMethod,
        COUNT(*) AS customers,
        AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) AS segment_rate
    FROM telco
    GROUP BY Contract, PaymentMethod
    HAVING COUNT(*) >= 50
)
SELECT
    s.Contract,
    s.PaymentMethod,
    s.customers,
    ROUND(100.0 * s.segment_rate, 1)                    AS churn_rate_pct,
    ROUND(s.segment_rate / o.overall_rate, 2)           AS lift_vs_overall,
    RANK() OVER (ORDER BY s.segment_rate DESC)          AS risk_rank
FROM segments AS s
CROSS JOIN overall AS o
ORDER BY risk_rank;
