-- 在 Workbench 由管理员运行。结果中的随机密码仅保留在本机安全配置。
-- SQL 应用使用 OLIST_AI_MYSQL_*，既有 BI 用户继续按其原授权使用。
CREATE USER 'olist_ai_reader'@'localhost' IDENTIFIED BY RANDOM PASSWORD;

GRANT SELECT (
    `order_id`, `customer_state`, `purchase_date`, `order_year_month`, `purchase_year`,
    `order_status`, `item_amount`, `item_count`, `freight_amount`, `payment_amount`, `is_late_delivery`
) ON `ecommerce_analysis`.`fact_orders` TO 'olist_ai_reader'@'localhost';

GRANT SELECT (
    `order_id`, `category_id`, `purchase_date`, `order_year_month`, `order_status`, `price`, `freight_value`
) ON `ecommerce_analysis`.`fact_order_items` TO 'olist_ai_reader'@'localhost';

SHOW GRANTS FOR 'olist_ai_reader'@'localhost';
