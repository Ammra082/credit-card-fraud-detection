-- ============================================================
-- Feature Aggregation Queries
-- ============================================================
-- SQL-based feature engineering using window functions and CTEs.
-- These demonstrate production-level SQL for a payments platform.
-- ============================================================

-- 1. Rolling statistics using window functions
WITH txn_with_stats AS (
    SELECT
        transaction_id,
        amount,
        is_fraud,
        time_elapsed,
        -- Rolling average amount (last 100 transactions)
        AVG(amount) OVER (
            ORDER BY time_elapsed
            ROWS BETWEEN 100 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_amount_100,
        -- Rolling std deviation approximation
        AVG(amount * amount) OVER (
            ORDER BY time_elapsed
            ROWS BETWEEN 100 PRECEDING AND CURRENT ROW
        ) - POWER(AVG(amount) OVER (
            ORDER BY time_elapsed
            ROWS BETWEEN 100 PRECEDING AND CURRENT ROW
        ), 2) AS rolling_var_amount_100,
        -- Transaction count in rolling window
        COUNT(*) OVER (
            ORDER BY time_elapsed
            ROWS BETWEEN 100 PRECEDING AND CURRENT ROW
        ) AS rolling_txn_count_100,
        -- Max amount in rolling window
        MAX(amount) OVER (
            ORDER BY time_elapsed
            ROWS BETWEEN 50 PRECEDING AND CURRENT ROW
        ) AS rolling_max_amount_50
    FROM transactions
)
SELECT
    transaction_id,
    amount,
    is_fraud,
    rolling_avg_amount_100,
    rolling_var_amount_100,
    rolling_txn_count_100,
    rolling_max_amount_50,
    -- Amount deviation from rolling mean
    amount - rolling_avg_amount_100 AS amount_deviation,
    -- Amount as ratio of rolling max
    CASE
        WHEN rolling_max_amount_50 > 0 THEN amount / rolling_max_amount_50
        ELSE 0
    END AS amount_ratio_to_max
FROM txn_with_stats;

-- 2. Populate daily summary table
INSERT OR REPLACE INTO daily_transaction_summary
SELECT
    CAST(time_elapsed / 86400 AS INTEGER)   AS date_bucket,
    COUNT(*)                                AS total_transactions,
    SUM(is_fraud)                           AS total_fraud,
    ROUND(1.0 * SUM(is_fraud) / COUNT(*), 6) AS fraud_rate,
    ROUND(AVG(amount), 2)                   AS avg_amount,
    ROUND(AVG(CASE WHEN is_fraud = 1 THEN amount END), 2) AS avg_fraud_amount,
    ROUND(MAX(amount), 2)                   AS max_amount,
    ROUND(SUM(amount), 2)                   AS total_volume
FROM transactions
GROUP BY date_bucket;
