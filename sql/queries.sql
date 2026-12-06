-- Q1 Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2 Subscribers who never successfully recharged

SELECT
    s.subscriber_id,
    s.city,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3 Ranking subscribers by total successful recharge within city

WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_successful_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT
    city,
    subscriber_id,
    total_successful_recharge,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge DESC
    ) AS rank_num,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge DESC
    ) AS dense_rank_num,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge DESC, subscriber_id
    ) AS row_num
FROM subscriber_totals
ORDER BY city, total_successful_recharge DESC, subscriber_id;


-- Q4 Running total for TP00010

SELECT
    recharge_date,
    recharge_id,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date, recharge_id;
