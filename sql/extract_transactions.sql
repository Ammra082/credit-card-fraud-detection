-- ============================================================
-- Data Extraction Queries
-- ============================================================
-- These queries demonstrate SQL skills for extracting and
-- preparing transaction data for analysis.
-- ============================================================

-- 1. Basic fraud overview
SELECT
    is_fraud,
    COUNT(*)                            AS transaction_count,
    ROUND(AVG(amount), 2)               AS avg_amount,
    ROUND(MIN(amount), 2)               AS min_amount,
    ROUND(MAX(amount), 2)               AS max_amount,
    ROUND(SUM(amount), 2)               AS total_volume
FROM transactions
GROUP BY is_fraud;

-- 2. Amount distribution buckets
SELECT
    CASE
        WHEN amount < 10     THEN '0-10'
        WHEN amount < 50     THEN '10-50'
        WHEN amount < 100    THEN '50-100'
        WHEN amount < 500    THEN '100-500'
        WHEN amount < 1000   THEN '500-1000'
        ELSE '1000+'
    END                                 AS amount_bucket,
    COUNT(*)                            AS total_txns,
    SUM(is_fraud)                       AS fraud_txns,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY amount_bucket
ORDER BY MIN(amount);

-- 3. Time-based analysis (hourly pattern)
-- time_elapsed is in seconds; convert to hours
SELECT
    CAST(time_elapsed / 3600 AS INTEGER) AS hour_bucket,
    COUNT(*)                             AS total_txns,
    SUM(is_fraud)                        AS fraud_txns,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                AS avg_amount
FROM transactions
GROUP BY hour_bucket
ORDER BY hour_bucket;

-- 4. Top features correlated with fraud (using average comparison)
SELECT
    'V1'  AS feature, ROUND(AVG(CASE WHEN is_fraud=1 THEN v1 END) - AVG(CASE WHEN is_fraud=0 THEN v1 END), 4) AS mean_diff FROM transactions
UNION ALL SELECT 'V2',  ROUND(AVG(CASE WHEN is_fraud=1 THEN v2  END) - AVG(CASE WHEN is_fraud=0 THEN v2  END), 4) FROM transactions
UNION ALL SELECT 'V3',  ROUND(AVG(CASE WHEN is_fraud=1 THEN v3  END) - AVG(CASE WHEN is_fraud=0 THEN v3  END), 4) FROM transactions
UNION ALL SELECT 'V4',  ROUND(AVG(CASE WHEN is_fraud=1 THEN v4  END) - AVG(CASE WHEN is_fraud=0 THEN v4  END), 4) FROM transactions
UNION ALL SELECT 'V14', ROUND(AVG(CASE WHEN is_fraud=1 THEN v14 END) - AVG(CASE WHEN is_fraud=0 THEN v14 END), 4) FROM transactions
UNION ALL SELECT 'V17', ROUND(AVG(CASE WHEN is_fraud=1 THEN v17 END) - AVG(CASE WHEN is_fraud=0 THEN v17 END), 4) FROM transactions
ORDER BY ABS(mean_diff) DESC;

-- 5. Extract balanced sample for modeling (all fraud + random legit)
SELECT * FROM transactions WHERE is_fraud = 1
UNION ALL
SELECT * FROM (
    SELECT * FROM transactions WHERE is_fraud = 0
    ORDER BY RANDOM()
    LIMIT (SELECT COUNT(*) * 2 FROM transactions WHERE is_fraud = 1)
);
