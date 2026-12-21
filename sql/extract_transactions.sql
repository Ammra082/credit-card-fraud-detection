-- Exploratory summaries use only the training period.
CREATE VIEW amount_summary AS
WITH bands AS (
    SELECT amount, is_fraud,
        CASE WHEN amount < 10 THEN '[0,10)'
             WHEN amount < 50 THEN '[10,50)'
             WHEN amount < 100 THEN '[50,100)'
             WHEN amount < 500 THEN '[100,500)'
             WHEN amount < 1000 THEN '[500,1000)'
             ELSE '[1000,+inf)' END AS amount_band
    FROM transactions WHERE time_elapsed < 86400
)
SELECT amount_band, COUNT(*) AS transactions, SUM(is_fraud) AS fraud,
       ROUND(100.0 * AVG(is_fraud), 4) AS fraud_pct
FROM bands GROUP BY amount_band ORDER BY MIN(amount);

CREATE VIEW hourly_summary AS
SELECT CAST(time_elapsed / 3600 AS INTEGER) AS elapsed_hour,
       COUNT(*) AS transactions, SUM(is_fraud) AS fraud,
       ROUND(100.0 * AVG(is_fraud), 4) AS fraud_pct
FROM transactions WHERE time_elapsed < 86400
GROUP BY elapsed_hour ORDER BY elapsed_hour;
