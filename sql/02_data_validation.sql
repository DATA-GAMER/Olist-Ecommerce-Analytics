
-- ============================================================
-- Olist 电商数据分析项目
-- 文件：02_data_validation.sql
-- 功能：原始数据完整性与质量审计
-- 环境：MySQL 8.0+
-- 数据库：ecommerce_analysis
--
-- 注意：
-- 1. 原始数据全部以 TEXT 类型导入
-- 2. 本脚本只读，不修改任何原始数据
-- 3. 订单、支付、商品、评价存在不同业务粒度
-- ============================================================

USE ecommerce_analysis;


-- ============================================================
-- 01. 数据表完整性检查
-- ============================================================

SELECT
    'orders' AS table_name,
    COUNT(*) AS row_count
FROM orders

UNION ALL
SELECT 'customers', COUNT(*) FROM customers

UNION ALL
SELECT 'order_items', COUNT(*) FROM order_items

UNION ALL
SELECT 'order_payments', COUNT(*) FROM order_payments

UNION ALL
SELECT 'order_reviews', COUNT(*) FROM order_reviews

UNION ALL
SELECT 'products', COUNT(*) FROM products

UNION ALL
SELECT 'sellers', COUNT(*) FROM sellers

UNION ALL
SELECT 'geolocation', COUNT(*) FROM geolocation

UNION ALL
SELECT 'category_translation', COUNT(*)
FROM category_translation;


-- ============================================================
-- 02. 核心业务主键唯一性检查
-- ============================================================

SELECT
    'orders' AS table_name,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT order_id) AS unique_ids,
    COUNT(*) - COUNT(DISTINCT order_id)
        AS duplicate_rows,
    SUM(order_id IS NULL OR TRIM(order_id) = '')
        AS missing_ids
FROM orders

UNION ALL

SELECT
    'customers',
    COUNT(*),
    COUNT(DISTINCT customer_id),
    COUNT(*) - COUNT(DISTINCT customer_id),
    SUM(customer_id IS NULL OR TRIM(customer_id) = '')
FROM customers

UNION ALL

SELECT
    'products',
    COUNT(*),
    COUNT(DISTINCT product_id),
    COUNT(*) - COUNT(DISTINCT product_id),
    SUM(product_id IS NULL OR TRIM(product_id) = '')
FROM products

UNION ALL

SELECT
    'sellers',
    COUNT(*),
    COUNT(DISTINCT seller_id),
    COUNT(*) - COUNT(DISTINCT seller_id),
    SUM(seller_id IS NULL OR TRIM(seller_id) = '')
FROM sellers;


-- ============================================================
-- 03. 订单商品复合键重复检查
-- 业务粒度：order_id + order_item_id
-- ============================================================

SELECT
    order_id,
    order_item_id,
    COUNT(*) AS duplicate_count
FROM order_items
GROUP BY
    order_id,
    order_item_id
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 100;


-- ============================================================
-- 04. 支付记录复合键重复检查
-- 业务粒度：order_id + payment_sequential
-- ============================================================

SELECT
    order_id,
    payment_sequential,
    COUNT(*) AS duplicate_count
FROM order_payments
GROUP BY
    order_id,
    payment_sequential
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 100;


-- ============================================================
-- 05. 订单状态分布
-- ============================================================

SELECT
    order_status,
    COUNT(*) AS order_count,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM orders),
        2
    ) AS percentage
FROM orders
GROUP BY order_status
ORDER BY order_count DESC;


-- ============================================================
-- 06. 订单关键时间字段缺失情况
-- ============================================================

SELECT
    COUNT(*) AS total_orders,

    SUM(
        order_purchase_timestamp IS NULL
        OR TRIM(order_purchase_timestamp) = ''
    ) AS missing_purchase_time,

    SUM(
        order_approved_at IS NULL
        OR TRIM(order_approved_at) = ''
    ) AS missing_approved_time,

    SUM(
        order_delivered_carrier_date IS NULL
        OR TRIM(order_delivered_carrier_date) = ''
    ) AS missing_carrier_time,

    SUM(
        order_delivered_customer_date IS NULL
        OR TRIM(order_delivered_customer_date) = ''
    ) AS missing_delivery_time,

    SUM(
        order_estimated_delivery_date IS NULL
        OR TRIM(order_estimated_delivery_date) = ''
    ) AS missing_estimated_time

FROM orders;


-- ============================================================
-- 07. 不同订单状态的缺失情况
-- 检查未签收订单是否集中在取消/未完成状态
-- ============================================================

SELECT
    order_status,

    COUNT(*) AS total_orders,

    SUM(
        order_approved_at IS NULL
        OR TRIM(order_approved_at) = ''
    ) AS missing_approved_time,

    SUM(
        order_delivered_customer_date IS NULL
        OR TRIM(order_delivered_customer_date) = ''
    ) AS missing_delivery_time

FROM orders
GROUP BY order_status
ORDER BY total_orders DESC;


-- ============================================================
-- 08. 客户标识检查
-- customer_id：订单关联用客户记录ID
-- customer_unique_id：跨订单识别实际客户
-- ============================================================

SELECT
    COUNT(*) AS customer_records,

    COUNT(DISTINCT customer_id)
        AS unique_customer_ids,

    COUNT(DISTINCT customer_unique_id)
        AS unique_actual_customers,

    SUM(
        customer_unique_id IS NULL
        OR TRIM(customer_unique_id) = ''
    ) AS missing_unique_ids

FROM customers;


-- ============================================================
-- 09. 跨表关联完整性
-- 先聚合为订单级，避免多对多连接造成重复计数
-- ============================================================

SELECT
    COUNT(*) AS total_orders,

    SUM(c.customer_id IS NULL)
        AS missing_customer,

    SUM(i.order_id IS NULL)
        AS missing_items,

    SUM(p.order_id IS NULL)
        AS missing_payment,

    SUM(r.order_id IS NULL)
        AS missing_reviews

FROM orders o

LEFT JOIN customers c
    ON o.customer_id = c.customer_id

LEFT JOIN (
    SELECT DISTINCT order_id
    FROM order_items
) i
    ON o.order_id = i.order_id

LEFT JOIN (
    SELECT DISTINCT order_id
    FROM order_payments
) p
    ON o.order_id = p.order_id

LEFT JOIN (
    SELECT DISTINCT order_id
    FROM order_reviews
) r
    ON o.order_id = r.order_id;


-- ============================================================
-- 10. 订单商品与支付记录关联基数
-- ============================================================

SELECT
    'order_items' AS table_name,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT order_id) AS related_orders
FROM order_items

UNION ALL

SELECT
    'order_payments',
    COUNT(*),
    COUNT(DISTINCT order_id)
FROM order_payments

UNION ALL

SELECT
    'order_reviews',
    COUNT(*),
    COUNT(DISTINCT order_id)
FROM order_reviews;


-- ============================================================
-- 11. 商品、商家关联完整性
-- ============================================================

SELECT
    COUNT(*) AS total_item_rows,

    SUM(p.product_id IS NULL)
        AS missing_product,

    SUM(s.seller_id IS NULL)
        AS missing_seller

FROM order_items i

LEFT JOIN products p
    ON i.product_id = p.product_id

LEFT JOIN sellers s
    ON i.seller_id = s.seller_id;


-- ============================================================
-- 12. 商品金额检查
-- 原始金额以TEXT保存
-- 在确认格式有效后才能转换为DECIMAL
-- ============================================================

SELECT
    COUNT(*) AS total_items,

    SUM(
        price IS NULL
        OR TRIM(price) = ''
    ) AS missing_price,

    SUM(
        price IS NOT NULL
        AND TRIM(price) <> ''
        AND price NOT REGEXP
            '^[0-9]+([.][0-9]+)?$'
    ) AS invalid_price,

    SUM(
        CASE
            WHEN price REGEXP
                '^[0-9]+([.][0-9]+)?$'
            THEN CAST(price AS DECIMAL(15,2)) < 0
            ELSE 0
        END
    ) AS negative_price,

    SUM(
        CASE
            WHEN price REGEXP
                '^[0-9]+([.][0-9]+)?$'
            THEN CAST(price AS DECIMAL(15,2)) = 0
            ELSE 0
        END
    ) AS zero_price

FROM order_items;


-- ============================================================
-- 13. 支付金额检查
-- ============================================================

SELECT
    COUNT(*) AS total_payments,

    SUM(
        payment_value IS NULL
        OR TRIM(payment_value) = ''
    ) AS missing_payment_value,

    SUM(
        payment_value IS NOT NULL
        AND TRIM(payment_value) <> ''
        AND payment_value NOT REGEXP
            '^[0-9]+([.][0-9]+)?$'
    ) AS invalid_payment_value,

    SUM(
        CASE
            WHEN payment_value REGEXP
                '^[0-9]+([.][0-9]+)?$'
            THEN CAST(payment_value AS DECIMAL(15,2)) < 0
            ELSE 0
        END
    ) AS negative_payment_value

FROM order_payments;


-- ============================================================
-- 14. 商品价格及运费描述性统计
-- 仅统计合法的非负数值
-- ============================================================

SELECT
    COUNT(*) AS valid_items,

    ROUND(
        AVG(CAST(price AS DECIMAL(15,2))), 2
    ) AS avg_price,

    MIN(CAST(price AS DECIMAL(15,2)))
        AS min_price,

    MAX(CAST(price AS DECIMAL(15,2)))
        AS max_price,

    ROUND(
        AVG(CAST(freight_value AS DECIMAL(15,2))),
        2
    ) AS avg_freight

FROM order_items

WHERE price REGEXP '^[0-9]+([.][0-9]+)?$'
  AND freight_value REGEXP
      '^[0-9]+([.][0-9]+)?$';


-- ============================================================
-- 15. 商品信息缺失情况
-- ============================================================

SELECT
    COUNT(*) AS total_products,

    SUM(
        product_category_name IS NULL
        OR TRIM(product_category_name) = ''
    ) AS missing_category,

    SUM(
        product_weight_g IS NULL
        OR TRIM(product_weight_g) = ''
    ) AS missing_weight,

    SUM(
        product_length_cm IS NULL
        OR TRIM(product_length_cm) = ''
    ) AS missing_length,

    SUM(
        product_height_cm IS NULL
        OR TRIM(product_height_cm) = ''
    ) AS missing_height,

    SUM(
        product_width_cm IS NULL
        OR TRIM(product_width_cm) = ''
    ) AS missing_width

FROM products;


-- ============================================================
-- 16. 评价数据完整性
-- 评价标题、正文是可选字段
-- ============================================================

SELECT
    COUNT(*) AS total_reviews,

    COUNT(DISTINCT review_id)
        AS unique_review_ids,

    COUNT(DISTINCT order_id)
        AS related_orders,

    SUM(
        review_comment_title IS NULL
        OR TRIM(review_comment_title) = ''
    ) AS missing_title,

    SUM(
        review_comment_message IS NULL
        OR TRIM(review_comment_message) = ''
    ) AS missing_message,

    SUM(
        review_score IS NULL
        OR TRIM(review_score) = ''
    ) AS missing_score

FROM order_reviews;


-- ============================================================
-- 17. 地理位置重复记录检查
-- 原始层仅检查，不删除
-- ============================================================

SELECT
    COUNT(*) AS total_rows,

    COUNT(
        DISTINCT
        geolocation_zip_code_prefix,
        geolocation_lat,
        geolocation_lng,
        geolocation_city,
        geolocation_state
    ) AS distinct_rows,

    COUNT(*) - COUNT(
        DISTINCT
        geolocation_zip_code_prefix,
        geolocation_lat,
        geolocation_lng,
        geolocation_city,
        geolocation_state
    ) AS duplicate_rows,

    COUNT(DISTINCT geolocation_zip_code_prefix)
        AS distinct_zip_prefixes

FROM geolocation;


-- ============================================================
-- 18. 检查邮编前缀是否重复
-- 同一个邮编可能对应多条地理坐标
-- ============================================================

SELECT
    geolocation_zip_code_prefix,
    COUNT(*) AS record_count
FROM geolocation
GROUP BY geolocation_zip_code_prefix
HAVING COUNT(*) > 1
ORDER BY record_count DESC
LIMIT 20;


-- ============================================================
-- 19. 时间字段格式检查
-- 原始时间字段为TEXT
-- ============================================================

SELECT
    COUNT(*) AS total_orders,

    SUM(
        order_purchase_timestamp IS NOT NULL
        AND TRIM(order_purchase_timestamp) <> ''
        AND STR_TO_DATE(
            order_purchase_timestamp,
            '%Y-%m-%d %H:%i:%s'
        ) IS NULL
    ) AS invalid_purchase_time,

    SUM(
        order_delivered_customer_date IS NOT NULL
        AND TRIM(order_delivered_customer_date) <> ''
        AND STR_TO_DATE(
            order_delivered_customer_date,
            '%Y-%m-%d %H:%i:%s'
        ) IS NULL
    ) AS invalid_delivery_time

FROM orders;


-- ============================================================
-- 20. 订单时间逻辑检查
-- 只针对已存在且有效的时间进行比较
-- ============================================================

SELECT
    COUNT(*) AS checked_orders,

    SUM(
        STR_TO_DATE(
            order_delivered_customer_date,
            '%Y-%m-%d %H:%i:%s'
        ) <
        STR_TO_DATE(
            order_purchase_timestamp,
            '%Y-%m-%d %H:%i:%s'
        )
    ) AS delivery_before_purchase,

    SUM(
        STR_TO_DATE(
            order_approved_at,
            '%Y-%m-%d %H:%i:%s'
        ) <
        STR_TO_DATE(
            order_purchase_timestamp,
            '%Y-%m-%d %H:%i:%s'
        )
    ) AS approval_before_purchase

FROM orders

WHERE order_purchase_timestamp IS NOT NULL
  AND TRIM(order_purchase_timestamp) <> '';


-- ============================================================
-- 21. 检查订单金额与支付金额差异
-- 先分别按订单聚合，再做JOIN
-- ============================================================

WITH item_amount AS (
    SELECT
        order_id,

        SUM(
            CASE
                WHEN price REGEXP
                    '^[0-9]+([.][0-9]+)?$'
                THEN CAST(price AS DECIMAL(15,2))
                ELSE 0
            END
        ) AS item_value,

        SUM(
            CASE
                WHEN freight_value REGEXP
                    '^[0-9]+([.][0-9]+)?$'
                THEN CAST(
                    freight_value AS DECIMAL(15,2)
                )
                ELSE 0
            END
        ) AS freight_value

    FROM order_items
    GROUP BY order_id
),

payment_amount AS (
    SELECT
        order_id,

        SUM(
            CASE
                WHEN payment_value REGEXP
                    '^[0-9]+([.][0-9]+)?$'
                THEN CAST(
                    payment_value AS DECIMAL(15,2)
                )
                ELSE 0
            END
        ) AS payment_value

    FROM order_payments
    GROUP BY order_id
)

SELECT
    COUNT(*) AS matched_orders,

    SUM(
        ABS(
            (i.item_value + i.freight_value)
            - p.payment_value
        ) > 0.01
    ) AS inconsistent_orders,

    ROUND(
        AVG(
            ABS(
                (i.item_value + i.freight_value)
                - p.payment_value
            )
        ),
        2
    ) AS avg_absolute_difference

FROM item_amount i

INNER JOIN payment_amount p
    ON i.order_id = p.order_id;


-- ============================================================
-- 22. 最终数据质量概览
-- ============================================================

SELECT
    '原始订单记录' AS metric,
    COUNT(*) AS metric_value
FROM orders

UNION ALL

SELECT
    '实际客户数量',
    COUNT(DISTINCT customer_unique_id)
FROM customers

UNION ALL

SELECT
    '订单商品明细',
    COUNT(*)
FROM order_items

UNION ALL

SELECT
    '支付记录',
    COUNT(*)
FROM order_payments

UNION ALL

SELECT
    '评价记录',
    COUNT(*)
FROM order_reviews

UNION ALL

SELECT
    '商品数量',
    COUNT(*)
FROM products

UNION ALL

SELECT
    '商家数量',
    COUNT(*)
FROM sellers;
