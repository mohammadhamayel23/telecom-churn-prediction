-- The five highest-paying customers in each contract type who churned,
-- using ROW_NUMBER() over a partition.
WITH ranked AS (
    SELECT
        customerID,
        Contract,
        MonthlyCharges,
        tenure,
        ROW_NUMBER() OVER (
            PARTITION BY Contract
            ORDER BY MonthlyCharges DESC
        ) AS rn
    FROM telco
    WHERE Churn = 'Yes'
)
SELECT customerID, Contract, MonthlyCharges, tenure
FROM ranked
WHERE rn <= 5
ORDER BY Contract, rn;
