-- Monthly revenue lost to churn, and the share of it by internet service.
-- TotalCharges has blank strings in this dataset, so only MonthlyCharges is used.
SELECT
    InternetService,
    COUNT(*)                                                   AS customers,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END), 0) AS monthly_revenue_churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END)
          / SUM(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END)) OVER (), 1)
                                                               AS share_of_churned_revenue_pct
FROM telco
GROUP BY InternetService
ORDER BY monthly_revenue_churned DESC;
