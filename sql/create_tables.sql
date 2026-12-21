-- One record per input row. ID preserves input order when timestamps tie.
CREATE TABLE transactions (
    transaction_id INTEGER PRIMARY KEY,
    time_elapsed REAL NOT NULL CHECK(time_elapsed >= 0),
    amount REAL NOT NULL CHECK(amount >= 0),
    is_fraud INTEGER NOT NULL CHECK(is_fraud IN (0,1))
);
CREATE INDEX by_time ON transactions(time_elapsed, transaction_id);
