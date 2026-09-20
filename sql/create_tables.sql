-- ============================================================
-- Credit Card Fraud Detection - Database Schema
-- ============================================================
-- This SQL simulates the schema that would exist in a
-- production payment processing system like i2c's platform.
-- ============================================================

-- Raw transaction table (as it would arrive from card network)
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    time_elapsed        REAL        NOT NULL,   -- seconds from first txn in dataset
    amount              REAL        NOT NULL,   -- transaction amount in USD
    is_fraud            INTEGER     NOT NULL DEFAULT 0,  -- 1 = fraudulent, 0 = legitimate
    -- PCA-transformed features (V1 - V28)
    -- In production, these would be raw fields like merchant_id, card_type, etc.
    v1  REAL, v2  REAL, v3  REAL, v4  REAL, v5  REAL,
    v6  REAL, v7  REAL, v8  REAL, v9  REAL, v10 REAL,
    v11 REAL, v12 REAL, v13 REAL, v14 REAL, v15 REAL,
    v16 REAL, v17 REAL, v18 REAL, v19 REAL, v20 REAL,
    v21 REAL, v22 REAL, v23 REAL, v24 REAL, v25 REAL,
    v26 REAL, v27 REAL, v28 REAL,
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for faster fraud analysis queries
CREATE INDEX IF NOT EXISTS idx_transactions_fraud ON transactions(is_fraud);
CREATE INDEX IF NOT EXISTS idx_transactions_amount ON transactions(amount);
CREATE INDEX IF NOT EXISTS idx_transactions_time ON transactions(time_elapsed);

-- Aggregated daily summary table (materialized view pattern)
CREATE TABLE IF NOT EXISTS daily_transaction_summary (
    date_bucket         TEXT        PRIMARY KEY,
    total_transactions  INTEGER     NOT NULL,
    total_fraud         INTEGER     NOT NULL,
    fraud_rate          REAL        NOT NULL,
    avg_amount          REAL        NOT NULL,
    avg_fraud_amount    REAL,
    max_amount          REAL        NOT NULL,
    total_volume        REAL        NOT NULL
);
