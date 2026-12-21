-- Prior transactions across the stream, not the history of one card.
CREATE VIEW prior_activity AS
WITH history AS (
    SELECT transaction_id, time_elapsed, amount,
           COUNT(*) OVER last100 AS prior_count,
           AVG(amount) OVER last100 AS prior_mean,
           MAX(amount) OVER last50 AS prior_max
    FROM transactions
    WINDOW last100 AS (ORDER BY time_elapsed, transaction_id
                       ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING),
           last50 AS (ORDER BY time_elapsed, transaction_id
                      ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING)
)
SELECT *, amount - prior_mean AS deviation,
       amount / NULLIF(prior_max, 0) AS relative_amount
FROM history;
