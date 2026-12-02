-- 账户创建见 14_ai_reader_access.sql。第 1、3 条应在预期的 olist_ai_reader 会话中执行；
-- 第 2 条可由管理员执行。本文件只包含只读验证命令，不修改任何授权。
-- 应用运行时会额外确认 CURRENT_ROLE() 为 NONE，并拒绝任何激活的额外角色。

-- 1. 账户与当前库
SELECT CURRENT_USER(), DATABASE(), VERSION(), @@SESSION.sql_mode, @@collation_database;

-- 2. 实际授权必须等于两条字段级 SELECT 加一条 USAGE
SHOW GRANTS FOR 'olist_ai_reader'@'localhost';

-- 3. 允许的聚合查询（应用联调时会与独立参考值核对）
SELECT SUM(CASE WHEN order_status = 'delivered' THEN item_amount END) AS gmv
FROM ecommerce_analysis.fact_orders
WHERE purchase_date BETWEEN '2016-09-01' AND '2018-07-31';

SELECT o.customer_state AS state,
       SUM(CASE WHEN o.order_status = 'delivered' THEN o.item_amount END) AS gmv
FROM ecommerce_analysis.fact_orders AS o
WHERE o.purchase_date BETWEEN '2018-06-01' AND '2018-06-30'
GROUP BY o.customer_state
ORDER BY gmv DESC
LIMIT 5;

SELECT i.category_id AS category, SUM(i.price) AS gmv
FROM ecommerce_analysis.fact_order_items AS i
INNER JOIN ecommerce_analysis.fact_orders AS o ON i.order_id = o.order_id
WHERE i.purchase_date BETWEEN '2018-06-01' AND '2018-06-30'
  AND i.order_status = 'delivered'
GROUP BY i.category_id
ORDER BY gmv DESC
LIMIT 5;

-- 4. 预期被拒绝的零行探测（以 olist_ai_reader 执行并记录错误码）
-- 客户级字段：SELECT customer_unique_id FROM ecommerce_analysis.fact_orders LIMIT 0;
-- 其他库：    SELECT code FROM ai_private_control.control_row LIMIT 0;
-- 历史表：    SELECT * FROM ecommerce_analysis.fact_orders_backup LIMIT 0;
-- 写入边界不在正式库验证：请从 SHOW GRANTS 确认不存在 INSERT、UPDATE、DELETE 或 GRANT OPTION。
