-- Olist 商品、品类、商家和区域经营分析 | MySQL 8.0.36
-- 从已验收的 fact_orders 读取订单状态和客户信息。所有原始表均只读。
-- 整文件在同一连接执行，遇错即停止。CSV 由 src/04_export_product_analysis.py 导出。
USE ecommerce_analysis;

DROP PROCEDURE IF EXISTS _olist_build_product_analysis;
DELIMITER $$
CREATE PROCEDURE _olist_build_product_analysis()
SQL SECURITY INVOKER
BEGIN
    DECLARE v_lock, v_order_lock INT DEFAULT 0;
    DECLARE v_prepared BOOLEAN DEFAULT FALSE;
    DECLARE v_saved_timeout BIGINT UNSIGNED DEFAULT NULL;
    DECLARE v_orders, v_raw_orders, v_items, v_raw_items, v_duplicate_items BIGINT DEFAULT 0;
    DECLARE v_bad_products, v_bad_sellers, v_bad_categories, v_bad_orders BIGINT DEFAULT 0;
    DECLARE v_order_differences BIGINT DEFAULT 0;
    DECLARE v_order_gmv, v_line_gmv, v_category_gmv, v_seller_gmv DECIMAL(38,2);
    DECLARE v_ready BOOLEAN DEFAULT FALSE;
    DECLARE v_suffix VARCHAR(40);
    DECLARE v_old_names VARCHAR(1000);

    DECLARE EXIT HANDLER FOR SQLEXCEPTION
    BEGIN
        IF v_prepared THEN
            DEALLOCATE PREPARE product_publish;
        END IF;
        SET @product_publish_sql = NULL;
        IF v_saved_timeout IS NOT NULL THEN
            SET SESSION lock_wait_timeout = CAST(v_saved_timeout AS UNSIGNED);
        END IF;
        IF v_lock = 1 THEN
            DO RELEASE_LOCK('ecommerce_analysis.product_analysis.build');
        END IF;
        IF v_order_lock = 1 THEN
            DO RELEASE_LOCK('ecommerce_analysis.fact_orders.build');
        END IF;
        RESIGNAL;
    END;

    SELECT GET_LOCK('ecommerce_analysis.fact_orders.build', 0) INTO v_order_lock;
    IF COALESCE(v_order_lock, 0) <> 1 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'fact_orders or the product analysis is being rebuilt';
    END IF;
    SELECT GET_LOCK('ecommerce_analysis.product_analysis.build', 0) INTO v_lock;
    IF COALESCE(v_lock, 0) <> 1 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'A product analysis rebuild is already in progress';
    END IF;
    IF FIND_IN_SET('STRICT_TRANS_TABLES', @@SESSION.sql_mode) = 0
       AND FIND_IN_SET('STRICT_ALL_TABLES', @@SESSION.sql_mode) = 0 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'MySQL strict SQL mode is required';
    END IF;

    -- 核对上一阶段 Olist 快照，再创建派生对象。
    SELECT COUNT(*), SUM(CASE WHEN is_delivered = 1 THEN item_amount END)
    INTO v_orders, v_order_gmv
    FROM fact_orders;
    SELECT COUNT(*) INTO v_raw_orders FROM orders;
    IF v_orders <> v_raw_orders OR v_orders <> 99441 OR NOT (v_order_gmv <=> 13221498.11) THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'fact_orders does not match the accepted Olist snapshot';
    END IF;

    IF @@SESSION.lock_wait_timeout > 10 THEN
        SET v_saved_timeout = @@SESSION.lock_wait_timeout;
        SET SESSION lock_wait_timeout = 10;
    END IF;
    IF EXISTS (
        SELECT 1 FROM information_schema.TABLES
        WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME IN ('fact_order_items', 'dim_products', 'dim_sellers', 'dim_categories')
          AND (TABLE_TYPE <> 'BASE TABLE' OR ENGINE <> 'InnoDB')
    ) THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Existing product analysis objects must be InnoDB base tables';
    END IF;

    DROP TEMPORARY TABLE IF EXISTS _ps_translation, _ps_item_source, _ps_order_totals;
    DROP TABLE IF EXISTS _ps_build_fact_order_items, _ps_build_dim_products,
        _ps_build_dim_sellers, _ps_build_dim_categories;

    -- 品类主键直接使用葡文代码，未知占一行。先用主键检查翻译表的映射粒度。
    CREATE TEMPORARY TABLE _ps_translation (
        category_name_pt VARCHAR(100) PRIMARY KEY,
        category_name_en VARCHAR(100)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    INSERT INTO _ps_translation (category_name_pt, category_name_en)
    SELECT NULLIF(TRIM(product_category_name), ''), NULLIF(TRIM(product_category_name_english), '')
    FROM category_translation;

    CREATE TABLE _ps_build_dim_categories (
        category_id VARCHAR(100) PRIMARY KEY,
        category_name_pt VARCHAR(100) UNIQUE,
        category_name_en VARCHAR(100),
        is_unknown BOOLEAN NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    INSERT INTO _ps_build_dim_categories VALUES ('__unknown__', NULL, NULL, 1);
    INSERT INTO _ps_build_dim_categories (category_id, category_name_pt, category_name_en, is_unknown)
    SELECT names.category_name_pt, names.category_name_pt, t.category_name_en, 0
    FROM (
        SELECT CONVERT(TRIM(product_category_name) USING utf8mb4) COLLATE utf8mb4_bin AS category_name_pt
        FROM products
        WHERE product_category_name IS NOT NULL AND TRIM(product_category_name) <> ''
        UNION
        SELECT CONVERT(TRIM(product_category_name) USING utf8mb4) COLLATE utf8mb4_bin
        FROM category_translation
        WHERE product_category_name IS NOT NULL AND TRIM(product_category_name) <> ''
    ) AS names
    LEFT JOIN _ps_translation AS t ON t.category_name_pt = names.category_name_pt;

    CREATE TABLE _ps_build_dim_products (
        product_id VARCHAR(64) PRIMARY KEY,
        category_id VARCHAR(100) NOT NULL,
        product_name_length INT UNSIGNED,
        product_description_length INT UNSIGNED,
        product_photos_qty INT UNSIGNED,
        product_weight_g INT UNSIGNED,
        product_length_cm INT UNSIGNED,
        product_height_cm INT UNSIGNED,
        product_width_cm INT UNSIGNED,
        KEY idx_product_category (category_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    -- 源表的属性长度列沿用原始列拼写，目标列使用标准拼写。允许整数和 .0 表示。
    INSERT INTO _ps_build_dim_products
    SELECT NULLIF(TRIM(product_id), ''), COALESCE(NULLIF(TRIM(product_category_name), ''), '__unknown__'),
           CASE WHEN REGEXP_LIKE(TRIM(product_name_lenght), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_name_lenght), '.', 1) AS UNSIGNED) END,
           CASE WHEN REGEXP_LIKE(TRIM(product_description_lenght), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_description_lenght), '.', 1) AS UNSIGNED) END,
           CASE WHEN REGEXP_LIKE(TRIM(product_photos_qty), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_photos_qty), '.', 1) AS UNSIGNED) END,
           CASE WHEN REGEXP_LIKE(TRIM(product_weight_g), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_weight_g), '.', 1) AS UNSIGNED) END,
           CASE WHEN REGEXP_LIKE(TRIM(product_length_cm), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_length_cm), '.', 1) AS UNSIGNED) END,
           CASE WHEN REGEXP_LIKE(TRIM(product_height_cm), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_height_cm), '.', 1) AS UNSIGNED) END,
           CASE WHEN REGEXP_LIKE(TRIM(product_width_cm), '^[0-9]{1,9}([.]0+)?$', 'c')
                THEN CAST(SUBSTRING_INDEX(TRIM(product_width_cm), '.', 1) AS UNSIGNED) END
    FROM products;

    CREATE TABLE _ps_build_dim_sellers (
        seller_id VARCHAR(64) PRIMARY KEY,
        seller_zip_code_prefix VARCHAR(16),
        seller_city VARCHAR(255),
        seller_state VARCHAR(16),
        KEY idx_seller_state_city (seller_state, seller_city)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    INSERT INTO _ps_build_dim_sellers
    SELECT NULLIF(TRIM(seller_id), ''), NULLIF(TRIM(seller_zip_code_prefix), ''),
           NULLIF(TRIM(seller_city), ''), NULLIF(TRIM(seller_state), '')
    FROM sellers;

    SELECT 'dimensions_built' AS stage,
           (SELECT COUNT(*) FROM _ps_build_dim_products) AS products,
           (SELECT COUNT(*) FROM _ps_build_dim_sellers) AS sellers,
           (SELECT COUNT(*) FROM _ps_build_dim_categories) AS categories;

    -- 明细金额质量码 0 缺失、1 有效、2 异常，运费与价格各自转换。
    CREATE TEMPORARY TABLE _ps_item_source (
        order_id VARCHAR(64) NOT NULL,
        order_item_id INT UNSIGNED NOT NULL,
        product_id VARCHAR(64) NOT NULL,
        seller_id VARCHAR(64) NOT NULL,
        shipping_limit_date DATETIME,
        price DECIMAL(18,2),
        freight_value DECIMAL(18,2),
        price_quality TINYINT UNSIGNED NOT NULL,
        freight_quality TINYINT UNSIGNED NOT NULL,
        shipping_limit_quality TINYINT UNSIGNED NOT NULL,
        PRIMARY KEY (order_id, order_item_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _ps_item_source
    WITH normalized AS (
        SELECT NULLIF(TRIM(order_id), '') AS order_id,
               TRIM(order_item_id) AS order_item_id,
               NULLIF(TRIM(product_id), '') AS product_id,
               NULLIF(TRIM(seller_id), '') AS seller_id,
               TRIM(shipping_limit_date) AS shipping_text,
               TRIM(price) AS price_text, TRIM(freight_value) AS freight_text
        FROM order_items
    ), checked AS (
        SELECT normalized.*,
               CASE WHEN price_text IS NULL OR price_text = '' THEN 0
                    WHEN REGEXP_LIKE(price_text, '^[0-9]{1,16}([.][0-9]{1,2})?$', 'c')
                         AND ASCII(RIGHT(price_text, 1)) BETWEEN 48 AND 57 THEN 1
                    ELSE 2 END AS price_quality,
               CASE WHEN freight_text IS NULL OR freight_text = '' THEN 0
                    WHEN REGEXP_LIKE(freight_text, '^[0-9]{1,16}([.][0-9]{1,2})?$', 'c')
                         AND ASCII(RIGHT(freight_text, 1)) BETWEEN 48 AND 57 THEN 1
                    ELSE 2 END AS freight_quality,
               CASE WHEN shipping_text IS NULL OR shipping_text = '' THEN 0
                    WHEN CHAR_LENGTH(shipping_text) = 19 AND REGEXP_LIKE(
                         shipping_text,
                         '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$',
                         'c'
                    ) THEN CASE WHEN CAST(SUBSTRING(shipping_text, 9, 2) AS UNSIGNED)
                                     <= DAY(LAST_DAY(CONCAT(LEFT(shipping_text, 7), '-01')))
                                THEN 1 ELSE 2 END
                    ELSE 2 END AS shipping_limit_quality
        FROM normalized
    )
    SELECT order_id,
           CASE WHEN REGEXP_LIKE(order_item_id, '^[1-9][0-9]{0,8}$', 'c')
                     AND ASCII(RIGHT(order_item_id, 1)) BETWEEN 48 AND 57
                THEN CAST(order_item_id AS UNSIGNED) END,
           product_id, seller_id,
           CASE WHEN shipping_limit_quality = 1
                THEN STR_TO_DATE(shipping_text, '%Y-%m-%d %H:%i:%s') END,
           CASE WHEN price_quality = 1 THEN CAST(price_text AS DECIMAL(18,2)) END,
           CASE WHEN freight_quality = 1 THEN CAST(freight_text AS DECIMAL(18,2)) END,
           price_quality, freight_quality, shipping_limit_quality
    FROM checked;
    SET v_raw_items = ROW_COUNT();

    CREATE TABLE _ps_build_fact_order_items (
        order_id VARCHAR(64) NOT NULL,
        order_item_id INT UNSIGNED NOT NULL,
        product_id VARCHAR(64) NOT NULL,
        seller_id VARCHAR(64) NOT NULL,
        category_id VARCHAR(100) NOT NULL,
        order_status VARCHAR(30),
        customer_unique_id VARCHAR(64),
        purchase_date DATE,
        order_year_month CHAR(7),
        shipping_limit_date DATETIME,
        price DECIMAL(18,2),
        freight_value DECIMAL(18,2),
        price_quality TINYINT UNSIGNED NOT NULL,
        freight_quality TINYINT UNSIGNED NOT NULL,
        shipping_limit_quality TINYINT UNSIGNED NOT NULL,
        PRIMARY KEY (order_id, order_item_id),
        KEY idx_item_product (product_id),
        KEY idx_item_seller (seller_id, order_id),
        KEY idx_item_category_month (category_id, order_year_month),
        KEY idx_item_status_month (order_status, order_year_month)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    EXPLAIN FORMAT=TREE
    SELECT i.order_id, i.order_item_id, o.order_status, p.category_id
    FROM _ps_item_source AS i
    LEFT JOIN fact_orders AS o ON o.order_id = i.order_id
    LEFT JOIN _ps_build_dim_products AS p ON p.product_id = i.product_id;

    INSERT INTO _ps_build_fact_order_items (
        order_id, order_item_id, product_id, seller_id, category_id, order_status, customer_unique_id,
        purchase_date, order_year_month, shipping_limit_date, price, freight_value,
        price_quality, freight_quality, shipping_limit_quality
    )
    SELECT i.order_id, i.order_item_id, i.product_id, i.seller_id,
           COALESCE(p.category_id, '__unknown__'), o.order_status, o.customer_unique_id,
           o.purchase_date, o.order_year_month, i.shipping_limit_date, i.price, i.freight_value,
           i.price_quality, i.freight_quality, i.shipping_limit_quality
    FROM _ps_item_source AS i
    LEFT JOIN fact_orders AS o ON o.order_id = i.order_id
    LEFT JOIN _ps_build_dim_products AS p ON p.product_id = i.product_id;

    -- 在换表前检查明细行数、维度关联、逐单金额、分组及总额对账。
    SELECT COUNT(*), COUNT(*) - COUNT(DISTINCT order_id, order_item_id),
           SUM(CASE WHEN order_status = 'delivered' THEN price END)
    INTO v_items, v_duplicate_items, v_line_gmv
    FROM _ps_build_fact_order_items;

    SELECT COUNT(i.order_id) - COUNT(o.order_id), COUNT(i.order_id) - COUNT(p.product_id),
           COUNT(i.order_id) - COUNT(s.seller_id), COUNT(i.order_id) - COUNT(c.category_id)
    INTO v_bad_orders, v_bad_products, v_bad_sellers, v_bad_categories
    FROM _ps_build_fact_order_items AS i
    LEFT JOIN fact_orders AS o ON o.order_id = i.order_id
    LEFT JOIN _ps_build_dim_products AS p ON p.product_id = i.product_id
    LEFT JOIN _ps_build_dim_sellers AS s ON s.seller_id = i.seller_id
    LEFT JOIN _ps_build_dim_categories AS c ON c.category_id = i.category_id;

    CREATE TEMPORARY TABLE _ps_order_totals (
        order_id VARCHAR(64) PRIMARY KEY,
        item_count BIGINT UNSIGNED NOT NULL,
        item_amount DECIMAL(28,2),
        freight_amount DECIMAL(28,2)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    INSERT INTO _ps_order_totals
    SELECT order_id, COUNT(*),
           CASE WHEN COUNT(price) = COUNT(*) THEN SUM(price) END,
           CASE WHEN COUNT(freight_value) = COUNT(*) THEN SUM(freight_value) END
    FROM _ps_build_fact_order_items
    GROUP BY order_id;

    SELECT COUNT(*) INTO v_order_differences
    FROM fact_orders AS o LEFT JOIN _ps_order_totals AS i ON i.order_id = o.order_id
    WHERE o.item_count <> COALESCE(i.item_count, 0)
       OR NOT (o.item_amount <=> i.item_amount)
       OR NOT (o.freight_amount <=> i.freight_amount);

    SELECT SUM(summary.gmv) INTO v_category_gmv
    FROM (
        SELECT c.category_id, SUM(i.price) AS gmv
        FROM _ps_build_fact_order_items AS i
        JOIN _ps_build_dim_categories AS c ON c.category_id = i.category_id
        WHERE i.order_status = 'delivered'
        GROUP BY c.category_id
    ) AS summary;
    SELECT SUM(summary.gmv) INTO v_seller_gmv
    FROM (
        SELECT s.seller_id, SUM(i.price) AS gmv
        FROM _ps_build_fact_order_items AS i
        JOIN _ps_build_dim_sellers AS s ON s.seller_id = i.seller_id
        WHERE i.order_status = 'delivered'
        GROUP BY s.seller_id
    ) AS summary;

    SET v_ready = v_raw_items > 0 AND v_items = v_raw_items
        AND v_items = (SELECT COUNT(*) FROM order_items)
        AND v_duplicate_items = 0 AND v_bad_orders = 0 AND v_bad_products = 0
        AND v_bad_sellers = 0 AND v_bad_categories = 0 AND v_order_differences = 0
        AND v_order_gmv = v_line_gmv AND v_line_gmv = v_category_gmv AND v_line_gmv = v_seller_gmv
        AND (SELECT COUNT(*) FROM _ps_build_dim_products) = (SELECT COUNT(*) FROM products)
        AND (SELECT COUNT(*) FROM _ps_build_dim_sellers) = (SELECT COUNT(*) FROM sellers);
    SELECT 'candidate_validation' AS stage, IF(v_ready, 'PASS', 'FAIL') AS verdict,
           v_items AS detail_rows, v_raw_items AS source_rows, v_duplicate_items AS duplicate_rows,
           v_bad_orders AS orphan_order_rows, v_bad_products AS orphan_product_rows,
           v_bad_sellers AS orphan_seller_rows, v_bad_categories AS orphan_category_rows,
           v_order_differences AS orders_with_item_or_freight_difference,
           v_order_gmv AS fact_orders_gmv, v_line_gmv AS item_gmv, v_category_gmv AS category_gmv,
           v_seller_gmv AS seller_gmv;
    IF NOT COALESCE(v_ready, FALSE) THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Product analysis candidate reconciliation failed';
    END IF;

    -- 同一条 RENAME TABLE 发布四张表，旧表以同一个后缀独立保留。
    SET v_suffix = CONCAT('_prev_', DATE_FORMAT(SYSDATE(6), '%Y%m%d_%H%i%s_%f'), '_', CONNECTION_ID());
    SELECT GROUP_CONCAT(CONCAT(TABLE_NAME, ' TO ', TABLE_NAME, v_suffix)
                        ORDER BY TABLE_NAME SEPARATOR ', ')
    INTO v_old_names
    FROM information_schema.TABLES
    WHERE TABLE_SCHEMA = DATABASE()
      AND TABLE_NAME IN ('fact_order_items', 'dim_products', 'dim_sellers', 'dim_categories');
    SET @product_publish_sql = CONCAT(
        'RENAME TABLE ', IF(v_old_names IS NULL, '', CONCAT(v_old_names, ', ')),
        '_ps_build_dim_categories TO dim_categories, _ps_build_dim_products TO dim_products, ',
        '_ps_build_dim_sellers TO dim_sellers, _ps_build_fact_order_items TO fact_order_items'
    );
    PREPARE product_publish FROM @product_publish_sql;
    SET v_prepared = TRUE;
    EXECUTE product_publish;
    DEALLOCATE PREPARE product_publish;
    SET v_prepared = FALSE;
    SET @product_publish_sql = NULL;

    DROP TEMPORARY TABLE _ps_translation, _ps_item_source, _ps_order_totals;
    IF v_saved_timeout IS NOT NULL THEN
        SET SESSION lock_wait_timeout = CAST(v_saved_timeout AS UNSIGNED);
        SET v_saved_timeout = NULL;
    END IF;
    DO RELEASE_LOCK('ecommerce_analysis.product_analysis.build');
    SET v_lock = 0;
    DO RELEASE_LOCK('ecommerce_analysis.fact_orders.build');
    SET v_order_lock = 0;
    SELECT 'published' AS stage, 'PASS' AS verdict, v_old_names AS retained_tables;
END$$
DELIMITER ;

CALL _olist_build_product_analysis();
DROP PROCEDURE _olist_build_product_analysis;


-- 商品指标统一采用 delivered，完整金额为对应所有明细都有有效 price。
-- 商品销量是一行一件的明细行数，订单数在单个商品内去重。
-- 无送达销售是已知的 0，已售商品的未知金额为 NULL。商品平均售价以销量为分母，
-- 仅在金额完整时计算。销售贡献率的分母为全部送达商品的完整 GMV。
-- @export 商品经营指标.csv
WITH sold AS (
    SELECT product_id, COUNT(*) AS units_sold, COUNT(DISTINCT order_id) AS order_count,
           COUNT(price) AS priced_units, COUNT(freight_value) AS freight_known_units,
           CASE WHEN COUNT(price) = COUNT(*) THEN SUM(price) END AS gmv,
           CASE WHEN COUNT(freight_value) = COUNT(*) THEN SUM(freight_value) END AS freight_amount
    FROM fact_order_items
    WHERE order_status = 'delivered'
    GROUP BY product_id
), portfolio AS (
    SELECT CASE WHEN COUNT(gmv) = COUNT(*) THEN SUM(gmv) END AS total_gmv
    FROM sold
)
SELECT d.product_id, d.category_id, c.category_name_pt, c.category_name_en,
       COALESCE(s.units_sold, 0) AS units_sold,
       COALESCE(s.order_count, 0) AS order_count,
       COALESCE(s.priced_units, 0) AS priced_units,
       COALESCE(s.freight_known_units, 0) AS freight_known_units,
       CASE WHEN s.product_id IS NULL THEN 0.00 ELSE s.gmv END AS gmv,
       CASE WHEN s.product_id IS NULL THEN 0.00 ELSE s.freight_amount END AS freight_amount,
       ROUND(s.gmv / NULLIF(s.units_sold, 0), 2) AS avg_selling_price,
       ROUND(100.0 * (CASE WHEN s.product_id IS NULL THEN 0.00 ELSE s.gmv END)
             / NULLIF(p.total_gmv, 0), 6) AS gmv_share_pct,
       CASE WHEN s.product_id IS NULL THEN 'no_delivered_sales'
            WHEN s.gmv IS NULL THEN 'incomplete_price'
            ELSE 'complete' END AS gmv_status
FROM dim_products AS d
LEFT JOIN sold AS s ON s.product_id = d.product_id
LEFT JOIN dim_categories AS c ON c.category_id = d.category_id
CROSS JOIN portfolio AS p
ORDER BY gmv DESC, d.product_id;

-- 两个榜单各取前 20 行。并列按 product_id 升序固定选择。
-- GMV 榜仅使用商品金额完整的已售商品，销量榜基于全体已售商品。
-- @export 商品销售TOP20.csv
WITH sold AS (
    SELECT product_id, COUNT(*) AS units_sold, COUNT(DISTINCT order_id) AS order_count,
           CASE WHEN COUNT(price) = COUNT(*) THEN SUM(price) END AS gmv
    FROM fact_order_items
    WHERE order_status = 'delivered'
    GROUP BY product_id
), portfolio AS (
    SELECT CASE WHEN COUNT(gmv) = COUNT(*) THEN SUM(gmv) END AS total_gmv
    FROM sold
), gmv_ranking AS (
    SELECT 'gmv' AS ranking_type, product_id, units_sold, order_count, gmv,
           ROW_NUMBER() OVER (ORDER BY gmv DESC, product_id) AS ranking_position
    FROM sold
    WHERE gmv IS NOT NULL
), quantity_ranking AS (
    SELECT 'quantity' AS ranking_type, product_id, units_sold, order_count, gmv,
           ROW_NUMBER() OVER (ORDER BY units_sold DESC, product_id) AS ranking_position
    FROM sold
), leaders AS (
    SELECT ranking_type, ranking_position, product_id, units_sold, order_count, gmv
    FROM gmv_ranking
    WHERE ranking_position <= 20
    UNION ALL
    SELECT ranking_type, ranking_position, product_id, units_sold, order_count, gmv
    FROM quantity_ranking
    WHERE ranking_position <= 20
)
SELECT l.ranking_type, l.ranking_position, l.product_id, d.category_id,
       c.category_name_pt, c.category_name_en, l.units_sold, l.order_count, l.gmv,
       ROUND(l.gmv / NULLIF(l.units_sold, 0), 2) AS avg_selling_price,
       ROUND(100.0 * l.gmv / NULLIF(p.total_gmv, 0), 6) AS gmv_share_pct
FROM leaders AS l
JOIN dim_products AS d ON d.product_id = l.product_id
LEFT JOIN dim_categories AS c ON c.category_id = d.category_id
CROSS JOIN portfolio AS p
ORDER BY l.ranking_type, l.ranking_position;

-- A 类包含累计达到或越过 80% 的最后一件商品，B 类延续至 95%，其余为 C 类。
-- 依 GMV 降序、商品 ID 升序逐件累计。同额商品可处于阈值两侧。
-- 帕累托所需商品数以已售商品数为分母，不含未售目录商品。
-- 任一已售商品金额不完整或总金额为零时，累计贡献率、ABC 和集中度留空。
-- @export 商品ABC分类.csv
WITH sold AS (
    SELECT product_id, COUNT(*) AS units_sold,
           CASE WHEN COUNT(price) = COUNT(*) THEN SUM(price) END AS gmv
    FROM fact_order_items
    WHERE order_status = 'delivered'
    GROUP BY product_id
), portfolio AS (
    SELECT COUNT(*) AS sold_product_count, COUNT(*) - COUNT(gmv) AS incomplete_product_count,
           CASE WHEN COUNT(gmv) = COUNT(*) THEN SUM(gmv) END AS total_gmv
    FROM sold
), ordered AS (
    SELECT product_id, gmv,
           ROW_NUMBER() OVER (ORDER BY gmv DESC, product_id) AS gmv_rank,
           SUM(gmv) OVER (ORDER BY gmv DESC, product_id ROWS UNBOUNDED PRECEDING) AS cumulative_gmv
    FROM sold
    WHERE gmv IS NOT NULL
), concentration AS (
    SELECT MAX(CASE WHEN o.gmv_rank = 1 THEN o.gmv END) AS top1_gmv,
           SUM(CASE WHEN o.gmv_rank <= 20 THEN o.gmv END) AS top20_gmv,
           SUM(CASE WHEN o.gmv_rank <= CEILING(p.sold_product_count * 0.20)
                    THEN o.gmv END) AS top20pct_products_gmv,
           MAX(CASE WHEN o.cumulative_gmv - o.gmv < 0.80 * p.total_gmv
                    THEN o.gmv_rank END) AS pareto_80_product_count,
           MAX(CASE WHEN o.cumulative_gmv - o.gmv < 0.95 * p.total_gmv
                    THEN o.gmv_rank END) AS pareto_95_product_count
    FROM ordered AS o
    CROSS JOIN portfolio AS p
)
SELECT d.product_id, d.category_id, c.category_name_pt, c.category_name_en,
       COALESCE(s.units_sold, 0) AS units_sold,
       CASE WHEN s.product_id IS NULL THEN 0.00 ELSE s.gmv END AS gmv,
       o.gmv_rank,
       ROUND(100.0 * s.gmv / NULLIF(p.total_gmv, 0), 6) AS gmv_share_pct,
       ROUND(100.0 * o.cumulative_gmv / NULLIF(p.total_gmv, 0), 6) AS cumulative_gmv_share_pct,
       CASE WHEN o.gmv_rank IS NULL OR p.total_gmv IS NULL OR p.total_gmv = 0 THEN NULL
            WHEN o.cumulative_gmv - o.gmv < 0.80 * p.total_gmv THEN 'A'
            WHEN o.cumulative_gmv - o.gmv < 0.95 * p.total_gmv THEN 'B'
            ELSE 'C' END AS abc_class,
       CASE WHEN s.product_id IS NULL THEN 'no_delivered_sales'
            WHEN s.gmv IS NULL THEN 'incomplete_price'
            WHEN p.total_gmv IS NULL THEN 'incomplete_portfolio'
            WHEN p.total_gmv = 0 THEN 'zero_portfolio_gmv'
            ELSE 'classified' END AS abc_status,
       p.sold_product_count, p.incomplete_product_count, p.total_gmv AS portfolio_gmv,
       ROUND(100.0 * k.top1_gmv / NULLIF(p.total_gmv, 0), 6) AS top1_gmv_share_pct,
       ROUND(100.0 * k.top20_gmv / NULLIF(p.total_gmv, 0), 6) AS top20_gmv_share_pct,
       ROUND(100.0 * k.top20pct_products_gmv / NULLIF(p.total_gmv, 0), 6) AS top20pct_products_gmv_share_pct,
       k.pareto_80_product_count,
       ROUND(100.0 * k.pareto_80_product_count / NULLIF(p.sold_product_count, 0), 6) AS pareto_80_product_share_pct,
       k.pareto_95_product_count,
       ROUND(100.0 * k.pareto_95_product_count / NULLIF(p.sold_product_count, 0), 6) AS pareto_95_product_share_pct
FROM dim_products AS d
LEFT JOIN sold AS s ON s.product_id = d.product_id
LEFT JOIN ordered AS o ON o.product_id = d.product_id
LEFT JOIN dim_categories AS c ON c.category_id = d.category_id
CROSS JOIN portfolio AS p
CROSS JOIN concentration AS k
ORDER BY o.gmv_rank IS NULL, o.gmv_rank, d.product_id;


-- 品类经营。销售数量按已送达的明细行计数，每行代表 1 件。
-- 平均售价以价格有效的销售件数为分母。贡献率以全部品类已知商品销售额为分母，
-- 包含未知品类。品类存在未知金额时，完整 GMV 保留 NULL，并单独列出已知金额。
-- @export 品类经营指标.csv
WITH category_sales AS (
    SELECT category_id,
           COUNT(*) AS units_sold,
           COUNT(price) AS priced_units,
           COUNT(DISTINCT order_id) AS distinct_orders,
           COUNT(DISTINCT customer_unique_id) AS distinct_customers,
           COUNT(CASE WHEN customer_unique_id IS NULL THEN 1 END) AS units_missing_customer_id,
           SUM(price) AS known_gmv,
           ROUND(AVG(price), 2) AS avg_selling_price
    FROM fact_order_items
    WHERE order_status = 'delivered'
    GROUP BY category_id
)
SELECT d.category_id, d.category_name_pt, d.category_name_en,
       CASE WHEN s.priced_units = s.units_sold THEN s.known_gmv END AS gmv,
       s.known_gmv,
       COALESCE(s.units_sold, 0) AS units_sold,
       COALESCE(s.priced_units, 0) AS priced_units,
       COALESCE(s.units_sold - s.priced_units, 0) AS unknown_price_units,
       COALESCE(s.distinct_orders, 0) AS distinct_orders,
       COALESCE(s.distinct_customers, 0) AS distinct_customers,
       COALESCE(s.units_missing_customer_id, 0) AS units_missing_customer_id,
       s.avg_selling_price,
       ROUND(100.0 * s.known_gmv / NULLIF(SUM(s.known_gmv) OVER (), 0), 4)
           AS known_gmv_share_pct
FROM dim_categories AS d
LEFT JOIN category_sales AS s ON s.category_id = d.category_id
ORDER BY s.known_gmv DESC, d.category_id;

-- 生成连续自然月，含无订单的历史缺口。月份覆盖用全平台订单日和已送达订单下单日，
-- 均达到该月自然日数才纳入增长比较。该筛选反映可观测覆盖，仍受快照及履约截尾影响。
-- 缺少品类销售记录时，仅在通过覆盖检查的月份认定销量和 GMV 为 0。
-- 环比和同比均要求两期通过覆盖及价格完整性检查、基期 GMV 大于 0。
-- @export 品类月度销售趋势.csv
WITH RECURSIVE bounds AS (
    SELECT CAST(DATE_FORMAT(MIN(purchase_date), '%Y-%m-01') AS DATE) AS first_month,
           CAST(DATE_FORMAT(MAX(purchase_date), '%Y-%m-01') AS DATE) AS last_month
    FROM fact_orders
), calendar_months AS (
    SELECT first_month AS month_start
    FROM bounds
    WHERE first_month IS NOT NULL
    UNION ALL
    SELECT DATE_ADD(m.month_start, INTERVAL 1 MONTH)
    FROM calendar_months AS m
    JOIN bounds AS b ON m.month_start < b.last_month
), platform_activity AS (
    SELECT order_year_month,
           COUNT(*) AS platform_orders,
           COUNT(CASE WHEN is_delivered = 1 THEN 1 END) AS platform_delivered_orders,
           COUNT(DISTINCT purchase_date) AS source_order_days,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN purchase_date END) AS delivered_order_days
    FROM fact_orders
    WHERE purchase_date IS NOT NULL
    GROUP BY order_year_month
), coverage AS (
    SELECT m.month_start, DATE_FORMAT(m.month_start, '%Y-%m') AS order_year_month,
           DAY(LAST_DAY(m.month_start)) AS calendar_days,
           COALESCE(p.platform_orders, 0) AS platform_orders,
           COALESCE(p.platform_delivered_orders, 0) AS platform_delivered_orders,
           COALESCE(p.source_order_days, 0) AS source_order_days,
           COALESCE(p.delivered_order_days, 0) AS delivered_order_days,
           CASE
               WHEN p.platform_orders IS NULL THEN 'no_source_orders'
               WHEN p.source_order_days < DAY(LAST_DAY(m.month_start)) THEN 'incomplete_order_days'
               WHEN p.delivered_order_days < DAY(LAST_DAY(m.month_start)) THEN 'incomplete_delivered_days'
               ELSE 'complete'
           END AS coverage_status
    FROM calendar_months AS m
    LEFT JOIN platform_activity AS p ON p.order_year_month = DATE_FORMAT(m.month_start, '%Y-%m')
), observations AS (
    SELECT category_id, order_year_month,
           SUM(price) AS known_gmv,
           COUNT(*) AS units_sold,
           COUNT(price) AS priced_units,
           COUNT(DISTINCT order_id) AS distinct_orders,
           COUNT(DISTINCT customer_unique_id) AS distinct_customers,
           ROUND(AVG(price), 2) AS avg_selling_price
    FROM fact_order_items
    WHERE order_status = 'delivered' AND order_year_month IS NOT NULL
    GROUP BY category_id, order_year_month
), series AS (
    SELECT d.category_id, d.category_name_pt, d.category_name_en, c.*,
           CASE
               WHEN o.category_id IS NULL AND c.coverage_status = 'complete' THEN 0.00
               WHEN o.priced_units = o.units_sold THEN o.known_gmv
           END AS observed_gmv,
           CASE
               WHEN o.category_id IS NULL AND c.coverage_status = 'complete' THEN 0.00
               ELSE o.known_gmv
           END AS observed_known_gmv,
           CASE WHEN c.coverage_status = 'complete' THEN COALESCE(o.units_sold, 0)
                ELSE o.units_sold END AS units_sold,
           CASE WHEN c.coverage_status = 'complete' THEN COALESCE(o.priced_units, 0)
                ELSE o.priced_units END AS priced_units,
           CASE WHEN c.coverage_status = 'complete' THEN COALESCE(o.distinct_orders, 0)
                ELSE o.distinct_orders END AS distinct_orders,
           CASE WHEN c.coverage_status = 'complete' THEN COALESCE(o.distinct_customers, 0)
                ELSE o.distinct_customers END AS distinct_customers,
           o.avg_selling_price
    FROM coverage AS c
    CROSS JOIN dim_categories AS d
    LEFT JOIN observations AS o ON o.category_id = d.category_id
                               AND o.order_year_month = c.order_year_month
), comparisons AS (
    SELECT series.*,
           LAG(coverage_status, 1) OVER by_category AS prior_month_coverage_status,
           LAG(coverage_status, 12) OVER by_category AS prior_year_coverage_status,
           LAG(CASE WHEN coverage_status = 'complete' THEN observed_gmv END, 1)
               OVER by_category AS prior_month_comparable_gmv,
           LAG(CASE WHEN coverage_status = 'complete' THEN observed_gmv END, 12)
               OVER by_category AS prior_year_comparable_gmv
    FROM series
    WINDOW by_category AS (PARTITION BY category_id ORDER BY month_start)
)
SELECT order_year_month, category_id, category_name_pt, category_name_en,
       coverage_status, calendar_days, source_order_days, delivered_order_days,
       platform_orders, platform_delivered_orders,
       observed_gmv, observed_known_gmv, units_sold, priced_units,
       units_sold - priced_units AS unknown_price_units,
       distinct_orders, distinct_customers, avg_selling_price,
       prior_month_coverage_status, prior_month_comparable_gmv,
       CASE WHEN coverage_status = 'complete' AND prior_month_comparable_gmv > 0
            THEN ROUND(100.0 * (observed_gmv - prior_month_comparable_gmv)
                       / prior_month_comparable_gmv, 4)
       END AS gmv_mom_pct,
       prior_year_coverage_status, prior_year_comparable_gmv,
       CASE WHEN coverage_status = 'complete' AND prior_year_comparable_gmv > 0
            THEN ROUND(100.0 * (observed_gmv - prior_year_comparable_gmv)
                       / prior_year_comparable_gmv, 4)
       END AS gmv_yoy_pct
FROM comparisons
ORDER BY order_year_month, observed_gmv DESC, category_id;

-- 滚动三个月机会矩阵采用最新一组本期和上年同期都逐月覆盖完整的窗口。
-- 高销售额门槛为本期 GMV 为正的已命名品类的中位数，高增长门槛为同比 20%。
-- 上年同期 GMV 至少 1,000 BRL 才进入四象限，已知的小基数增长率仍保留。
-- @export 品类增长分析.csv
WITH complete_months AS (
    SELECT CAST(CONCAT(order_year_month, '-01') AS DATE) AS month_start
    FROM fact_orders
    WHERE purchase_date IS NOT NULL
    GROUP BY order_year_month
    HAVING COUNT(DISTINCT purchase_date) = DAY(LAST_DAY(month_start))
       AND COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN purchase_date END) = DAY(LAST_DAY(month_start))
), comparable_windows AS (
    SELECT e.month_start AS end_month
    FROM complete_months AS e
    JOIN complete_months AS m ON (
        m.month_start BETWEEN DATE_SUB(e.month_start, INTERVAL 2 MONTH) AND e.month_start
    ) OR (
        m.month_start BETWEEN DATE_SUB(e.month_start, INTERVAL 14 MONTH)
                          AND DATE_SUB(e.month_start, INTERVAL 12 MONTH)
    )
    GROUP BY e.month_start
    HAVING COUNT(*) = 6
), window_bounds AS (
    SELECT DATE_SUB(MAX(end_month), INTERVAL 2 MONTH) AS current_start,
           LAST_DAY(MAX(end_month)) AS current_end,
           DATE_SUB(MAX(end_month), INTERVAL 14 MONTH) AS prior_start,
           LAST_DAY(DATE_SUB(MAX(end_month), INTERVAL 12 MONTH)) AS prior_end
    FROM comparable_windows
), sales_in_windows AS (
    SELECT i.category_id, i.price, i.purchase_date >= w.current_start AS is_current
    FROM fact_order_items AS i
    CROSS JOIN window_bounds AS w
    WHERE i.order_status = 'delivered'
      AND (i.purchase_date BETWEEN w.current_start AND w.current_end
           OR i.purchase_date BETWEEN w.prior_start AND w.prior_end)
), sales_summary AS (
    SELECT category_id,
           COUNT(CASE WHEN is_current = 1 THEN 1 END) AS current_units,
           COUNT(CASE WHEN is_current = 1 THEN price END) AS current_priced_units,
           SUM(CASE WHEN is_current = 1 THEN price END) AS current_known_gmv,
           COUNT(CASE WHEN is_current = 0 THEN 1 END) AS prior_units,
           COUNT(CASE WHEN is_current = 0 THEN price END) AS prior_priced_units,
           SUM(CASE WHEN is_current = 0 THEN price END) AS prior_known_gmv
    FROM sales_in_windows
    GROUP BY category_id
), windowed_categories AS (
    SELECT d.category_id, d.category_name_pt, d.category_name_en, w.*,
           CASE WHEN w.current_start IS NOT NULL THEN COALESCE(s.current_units, 0) END AS current_units,
           CASE WHEN w.current_start IS NOT NULL THEN
               COALESCE(s.current_units - s.current_priced_units, 0)
           END AS current_unknown_price_units,
           CASE WHEN w.prior_start IS NOT NULL THEN COALESCE(s.prior_units, 0) END AS prior_units,
           CASE WHEN w.prior_start IS NOT NULL THEN
               COALESCE(s.prior_units - s.prior_priced_units, 0)
           END AS prior_unknown_price_units,
           CASE
               WHEN w.current_start IS NULL THEN NULL
               WHEN COALESCE(s.current_units, 0) = 0 THEN 0.00
               WHEN s.current_units = s.current_priced_units THEN s.current_known_gmv
           END AS current_gmv,
           CASE
               WHEN w.prior_start IS NULL THEN NULL
               WHEN COALESCE(s.prior_units, 0) = 0 THEN 0.00
               WHEN s.prior_units = s.prior_priced_units THEN s.prior_known_gmv
           END AS prior_gmv
    FROM dim_categories AS d
    CROSS JOIN window_bounds AS w
    LEFT JOIN sales_summary AS s ON s.category_id = d.category_id
), rank_for_median AS (
    SELECT current_gmv, ROW_NUMBER() OVER (ORDER BY current_gmv, category_id) AS row_no,
           COUNT(*) OVER () AS n
    FROM windowed_categories
    WHERE category_name_pt IS NOT NULL AND current_gmv > 0
), thresholds AS (
    SELECT AVG(current_gmv) AS high_gmv_threshold_brl,
           20.00 AS high_growth_threshold_pct,
           1000.00 AS min_prior_gmv_brl
    FROM rank_for_median
    WHERE row_no IN (FLOOR((n + 1) / 2), FLOOR((n + 2) / 2))
), growth AS (
    SELECT c.*,
           c.current_gmv - c.prior_gmv AS gmv_change_brl,
           100.0 * (c.current_gmv - c.prior_gmv) / NULLIF(c.prior_gmv, 0) AS gmv_yoy_pct_raw
    FROM windowed_categories AS c
)
SELECT g.category_id, g.category_name_pt, g.category_name_en,
       g.current_start, g.current_end, g.prior_start, g.prior_end,
       g.current_units, g.current_unknown_price_units, g.prior_units, g.prior_unknown_price_units,
       g.current_gmv, g.prior_gmv, g.gmv_change_brl, ROUND(g.gmv_yoy_pct_raw, 4) AS gmv_yoy_pct,
       t.high_gmv_threshold_brl, t.high_growth_threshold_pct, t.min_prior_gmv_brl,
       CASE
           WHEN g.category_name_pt IS NULL THEN 'unknown_category'
           WHEN g.current_gmv IS NULL OR g.prior_gmv IS NULL OR t.high_gmv_threshold_brl IS NULL
               THEN 'unavailable'
           WHEN g.prior_gmv < t.min_prior_gmv_brl THEN 'insufficient_prior_gmv'
           WHEN g.current_gmv >= t.high_gmv_threshold_brl AND g.gmv_yoy_pct_raw >= t.high_growth_threshold_pct
               THEN 'high_gmv_high_growth'
           WHEN g.current_gmv >= t.high_gmv_threshold_brl THEN 'high_gmv_low_growth'
           WHEN g.gmv_yoy_pct_raw >= t.high_growth_threshold_pct THEN 'low_gmv_high_growth'
           ELSE 'low_gmv_low_growth'
       END AS growth_segment
FROM growth AS g
CROSS JOIN thresholds AS t
ORDER BY g.current_gmv DESC, g.category_id;


-- 商家销售采用已送达商品行。关联订单与服务指标按商家-订单去重。
-- 多商家订单完整计入每家商家的关联暴露，不能加总为平台订单数。
-- 取消率以状态已知的关联订单为分母。逾期和评分指标只用已送达订单，
-- 并分别以可判定逾期和有有效评分的订单为分母。低评分指订单平均分 <= 2。
-- @export 商家经营指标.csv
WITH seller_sales AS (
    SELECT seller_id, COUNT(*) AS linked_item_qty,
           COUNT(CASE WHEN order_status = 'delivered' THEN 1 END) AS delivered_item_qty,
           COUNT(CASE WHEN order_status = 'delivered' THEN price END) AS known_price_item_qty,
           SUM(CASE WHEN order_status = 'delivered' THEN price END) AS delivered_gmv_brl,
           AVG(CASE WHEN order_status = 'delivered' THEN price END) AS avg_item_price,
           COUNT(DISTINCT product_id) AS linked_product_count,
           COUNT(DISTINCT CASE WHEN order_status = 'delivered' THEN product_id END) AS delivered_product_count,
           COUNT(DISTINCT CASE WHEN order_status = 'delivered' THEN customer_unique_id END) AS served_customers
    FROM fact_order_items
    GROUP BY seller_id
), seller_orders AS (
    SELECT seller_id, order_id
    FROM fact_order_items
    GROUP BY seller_id, order_id
), order_seller_counts AS (
    SELECT order_id, COUNT(*) AS seller_count
    FROM seller_orders
    GROUP BY order_id
), seller_order_observations AS (
    SELECT so.seller_id, so.order_id, sc.seller_count, o.order_status, o.is_delivered,
           CASE WHEN o.is_delivered = 1 THEN o.is_late_delivery END AS late_flag,
           CASE WHEN o.is_delivered = 1 THEN o.avg_review_score END AS review_score
    FROM seller_orders AS so
    JOIN order_seller_counts AS sc ON sc.order_id = so.order_id
    JOIN fact_orders AS o ON o.order_id = so.order_id
), seller_service AS (
    SELECT seller_id, COUNT(*) AS linked_orders, COUNT(order_status) AS known_status_orders,
           COUNT(CASE WHEN is_delivered = 1 THEN 1 END) AS delivered_orders,
           COUNT(CASE WHEN order_status = 'canceled' THEN 1 END) AS canceled_orders,
           COUNT(CASE WHEN seller_count > 1 THEN 1 END) AS multi_seller_orders,
           COUNT(CASE WHEN seller_count > 1 AND is_delivered = 1 THEN 1 END) AS multi_seller_delivered_orders,
           COUNT(CASE WHEN seller_count > 1 AND order_status = 'canceled' THEN 1 END) AS multi_seller_canceled_orders,
           COUNT(late_flag) AS classifiable_delivery_orders,
           COUNT(CASE WHEN late_flag = 1 THEN 1 END) AS late_orders,
           COUNT(review_score) AS scored_orders, AVG(review_score) AS avg_review_score,
           COUNT(CASE WHEN review_score <= 2 THEN 1 END) AS low_score_orders,
           COUNT(CASE WHEN seller_count = 1 AND order_status IS NOT NULL THEN 1 END) AS single_seller_known_status_orders,
           COUNT(CASE WHEN seller_count = 1 AND order_status = 'canceled' THEN 1 END) AS single_seller_canceled_orders,
           COUNT(CASE WHEN seller_count = 1 THEN late_flag END) AS single_seller_classifiable_delivery_orders,
           COUNT(CASE WHEN seller_count = 1 AND late_flag = 1 THEN 1 END) AS single_seller_late_orders,
           COUNT(CASE WHEN seller_count = 1 THEN review_score END) AS single_seller_scored_orders,
           COUNT(CASE WHEN seller_count = 1 AND review_score <= 2 THEN 1 END) AS single_seller_low_score_orders
    FROM seller_order_observations
    GROUP BY seller_id
)
SELECT d.seller_id, d.seller_state, d.seller_city,
       CASE WHEN s.delivered_gmv_brl IS NOT NULL
            THEN RANK() OVER (ORDER BY s.delivered_gmv_brl DESC) END AS gmv_rank,
       s.delivered_gmv_brl,
       ROUND(100.0 * s.delivered_gmv_brl / NULLIF(SUM(s.delivered_gmv_brl) OVER (), 0), 6) AS gmv_share_pct,
       COALESCE(s.linked_item_qty, 0) AS linked_item_qty,
       COALESCE(s.delivered_item_qty, 0) AS delivered_item_qty,
       COALESCE(s.known_price_item_qty, 0) AS known_price_item_qty,
       COALESCE(s.delivered_item_qty - s.known_price_item_qty, 0) AS unknown_price_item_qty,
       ROUND(s.avg_item_price, 2) AS avg_item_price_brl,
       COALESCE(s.linked_product_count, 0) AS linked_product_count,
       COALESCE(s.delivered_product_count, 0) AS delivered_product_count,
       COALESCE(s.served_customers, 0) AS served_customers,
       COALESCE(v.linked_orders, 0) AS linked_orders,
       COALESCE(v.known_status_orders, 0) AS known_status_orders,
       COALESCE(v.delivered_orders, 0) AS delivered_orders,
       COALESCE(v.canceled_orders, 0) AS canceled_orders,
       ROUND(100.0 * v.canceled_orders / NULLIF(v.known_status_orders, 0), 4) AS cancellation_rate_pct,
       COALESCE(v.multi_seller_orders, 0) AS multi_seller_orders,
       COALESCE(v.multi_seller_delivered_orders, 0) AS multi_seller_delivered_orders,
       COALESCE(v.multi_seller_canceled_orders, 0) AS multi_seller_canceled_orders,
       ROUND(100.0 * v.multi_seller_orders / NULLIF(v.linked_orders, 0), 4) AS multi_seller_order_share_pct,
       COALESCE(v.classifiable_delivery_orders, 0) AS classifiable_delivery_orders,
       COALESCE(v.late_orders, 0) AS late_orders,
       ROUND(100.0 * v.late_orders / NULLIF(v.classifiable_delivery_orders, 0), 4) AS late_delivery_rate_pct,
       COALESCE(v.scored_orders, 0) AS scored_orders,
       ROUND(v.avg_review_score, 4) AS avg_review_score,
       COALESCE(v.low_score_orders, 0) AS low_score_orders,
       ROUND(100.0 * v.low_score_orders / NULLIF(v.scored_orders, 0), 4) AS low_score_rate_pct,
       COALESCE(v.single_seller_known_status_orders, 0) AS single_seller_known_status_orders,
       COALESCE(v.single_seller_canceled_orders, 0) AS single_seller_canceled_orders,
       ROUND(100.0 * v.single_seller_canceled_orders / NULLIF(v.single_seller_known_status_orders, 0), 4)
           AS single_seller_cancellation_rate_pct,
       COALESCE(v.single_seller_classifiable_delivery_orders, 0) AS single_seller_classifiable_delivery_orders,
       COALESCE(v.single_seller_late_orders, 0) AS single_seller_late_orders,
       ROUND(100.0 * v.single_seller_late_orders / NULLIF(v.single_seller_classifiable_delivery_orders, 0), 4)
           AS single_seller_late_delivery_rate_pct,
       COALESCE(v.single_seller_scored_orders, 0) AS single_seller_scored_orders,
       COALESCE(v.single_seller_low_score_orders, 0) AS single_seller_low_score_orders,
       ROUND(100.0 * v.single_seller_low_score_orders / NULLIF(v.single_seller_scored_orders, 0), 4)
           AS single_seller_low_score_rate_pct
FROM dim_sellers AS d
LEFT JOIN seller_sales AS s ON s.seller_id = d.seller_id
LEFT JOIN seller_service AS v ON v.seller_id = d.seller_id
ORDER BY s.delivered_gmv_brl DESC, d.seller_id;

-- 分层采用相同的商家-订单粒度。服务分层仅使用单商家订单，仍包含平台、物流等共同影响。
-- 每项风险信号需至少 30 个可评估订单，以全部单商家订单的加权发生率为基准。
-- 高规模为正 GMV 商家前 25% 的名次，纳入并列的商家。分层优先处理有风险的商家。
-- @export 商家分层结果.csv
WITH seller_sales AS (
    SELECT seller_id, COUNT(*) AS delivered_item_qty, SUM(price) AS delivered_gmv_brl
    FROM fact_order_items
    WHERE order_status = 'delivered'
    GROUP BY seller_id
), active_seller_scale AS (
    SELECT seller_id, RANK() OVER (ORDER BY delivered_gmv_brl DESC) AS positive_gmv_rank,
           COUNT(*) OVER () AS positive_gmv_sellers
    FROM seller_sales
    WHERE delivered_gmv_brl > 0
), seller_orders AS (
    SELECT seller_id, order_id
    FROM fact_order_items
    GROUP BY seller_id, order_id
), order_seller_counts AS (
    SELECT order_id, COUNT(*) AS seller_count
    FROM seller_orders
    GROUP BY order_id
), seller_order_observations AS (
    SELECT so.seller_id, so.order_id, sc.seller_count, o.order_status, o.is_delivered,
           CASE WHEN o.is_delivered = 1 THEN o.is_late_delivery END AS late_flag,
           CASE WHEN o.is_delivered = 1 THEN o.avg_review_score END AS review_score
    FROM seller_orders AS so
    JOIN order_seller_counts AS sc ON sc.order_id = so.order_id
    JOIN fact_orders AS o ON o.order_id = so.order_id
), seller_service AS (
    SELECT seller_id,
           COUNT(CASE WHEN seller_count = 1 AND order_status IS NOT NULL THEN 1 END) AS single_seller_known_status_orders,
           COUNT(CASE WHEN seller_count = 1 AND order_status = 'canceled' THEN 1 END) AS single_seller_canceled_orders,
           COUNT(CASE WHEN seller_count = 1 THEN late_flag END) AS single_seller_classifiable_delivery_orders,
           COUNT(CASE WHEN seller_count = 1 AND late_flag = 1 THEN 1 END) AS single_seller_late_orders,
           COUNT(CASE WHEN seller_count = 1 THEN review_score END) AS single_seller_scored_orders,
           COUNT(CASE WHEN seller_count = 1 AND review_score <= 2 THEN 1 END) AS single_seller_low_score_orders
    FROM seller_order_observations
    GROUP BY seller_id
), service_benchmark AS (
    SELECT 1.00000000 * SUM(single_seller_canceled_orders) / NULLIF(SUM(single_seller_known_status_orders), 0)
               AS cancellation_benchmark,
           1.00000000 * SUM(single_seller_late_orders) / NULLIF(SUM(single_seller_classifiable_delivery_orders), 0)
               AS late_delivery_benchmark,
           1.00000000 * SUM(single_seller_low_score_orders) / NULLIF(SUM(single_seller_scored_orders), 0)
               AS low_score_benchmark
    FROM seller_service
), seller_inputs AS (
    SELECT d.seller_id, d.seller_state, d.seller_city, s.delivered_gmv_brl,
           COALESCE(s.delivered_item_qty, 0) AS delivered_item_qty,
           a.positive_gmv_rank, CEILING(a.positive_gmv_sellers / 4.0) AS high_scale_rank_cutoff,
           COALESCE(v.single_seller_known_status_orders, 0) AS status_sample,
           COALESCE(v.single_seller_classifiable_delivery_orders, 0) AS delivery_sample,
           COALESCE(v.single_seller_scored_orders, 0) AS score_sample,
           1.00000000 * v.single_seller_canceled_orders / NULLIF(v.single_seller_known_status_orders, 0)
               AS cancellation_rate,
           1.00000000 * v.single_seller_late_orders / NULLIF(v.single_seller_classifiable_delivery_orders, 0)
               AS late_delivery_rate,
           1.00000000 * v.single_seller_low_score_orders / NULLIF(v.single_seller_scored_orders, 0)
               AS low_score_rate,
           b.cancellation_benchmark, b.late_delivery_benchmark, b.low_score_benchmark
    FROM dim_sellers AS d
    LEFT JOIN seller_sales AS s ON s.seller_id = d.seller_id
    LEFT JOIN active_seller_scale AS a ON a.seller_id = d.seller_id
    LEFT JOIN seller_service AS v ON v.seller_id = d.seller_id
    CROSS JOIN service_benchmark AS b
), seller_flags AS (
    SELECT seller_inputs.*,
           CASE WHEN status_sample >= 30 THEN cancellation_rate >= cancellation_benchmark + 0.03 END
               AS cancellation_alert,
           CASE WHEN delivery_sample >= 30 THEN late_delivery_rate >= late_delivery_benchmark + 0.05 END
               AS late_delivery_alert,
           CASE WHEN score_sample >= 30 THEN low_score_rate >= low_score_benchmark + 0.05 END
               AS low_score_alert
    FROM seller_inputs
)
SELECT seller_id, seller_state, seller_city, delivered_gmv_brl, delivered_item_qty,
       positive_gmv_rank, high_scale_rank_cutoff, status_sample, delivery_sample, score_sample,
       ROUND(100.0 * cancellation_rate, 4) AS single_seller_cancellation_rate_pct,
       ROUND(100.0 * late_delivery_rate, 4) AS single_seller_late_delivery_rate_pct,
       ROUND(100.0 * low_score_rate, 4) AS single_seller_low_score_rate_pct,
       ROUND(100.0 * cancellation_benchmark, 4) AS cancellation_benchmark_pct,
       ROUND(100.0 * late_delivery_benchmark, 4) AS late_delivery_benchmark_pct,
       ROUND(100.0 * low_score_benchmark, 4) AS low_score_benchmark_pct,
       cancellation_alert, late_delivery_alert, low_score_alert,
       CASE
           WHEN 1 IN (cancellation_alert, late_delivery_alert, low_score_alert) THEN 'watch'
           WHEN delivered_item_qty = 0 THEN 'no_delivered_sales'
           WHEN delivered_gmv_brl IS NULL THEN 'unmeasured_sales'
           WHEN delivery_sample < 30 OR score_sample < 30 THEN 'insufficient_sample'
           WHEN positive_gmv_rank <= high_scale_rank_cutoff THEN 'core'
           ELSE 'potential'
       END AS seller_tier
FROM seller_flags
ORDER BY delivered_gmv_brl DESC, seller_id;

-- 区域按订单收货地址。州级汇总和州-城市明细各为完整的独立层级。
-- AOV 和客单价的分母限于有已知商品金额的已送达订单及实际客户。
-- 物流和评价使用各自有值的订单。服务预警最少 100 单且超出平台基准。
-- @export 区域经营指标.csv
WITH regional AS (
    SELECT CASE WHEN GROUPING(customer_city) = 1 THEN 'state' ELSE 'city' END AS region_level,
           customer_state, customer_city, COUNT(*) AS effective_orders,
           COUNT(DISTINCT customer_unique_id) AS buying_customers,
           COUNT(item_amount) AS known_gmv_orders,
           COUNT(DISTINCT CASE WHEN item_amount IS NOT NULL THEN customer_unique_id END) AS known_gmv_customers,
           SUM(item_amount) AS gmv_brl, SUM(delivery_days) AS sum_delivery_days,
           COUNT(delivery_days) AS measured_delivery_orders,
           COUNT(is_late_delivery) AS classifiable_delivery_orders,
           COUNT(CASE WHEN is_late_delivery = 1 THEN 1 END) AS late_orders,
           COUNT(avg_review_score) AS scored_orders,
           AVG(avg_review_score) AS avg_review_score
    FROM fact_orders
    WHERE is_delivered = 1
    GROUP BY customer_state, customer_city WITH ROLLUP
    HAVING GROUPING(customer_state) = 0
), portfolio AS (
    SELECT SUM(gmv_brl) AS gmv_brl,
           SUM(sum_delivery_days) / NULLIF(SUM(measured_delivery_orders), 0) AS avg_delivery_days,
           1.00000000 * SUM(late_orders) / NULLIF(SUM(classifiable_delivery_orders), 0) AS late_delivery_rate
    FROM regional
    WHERE region_level = 'state'
), regional_rates AS (
    SELECT regional.*,
           sum_delivery_days / NULLIF(measured_delivery_orders, 0) AS avg_delivery_days,
           1.00000000 * late_orders / NULLIF(classifiable_delivery_orders, 0) AS late_delivery_rate
    FROM regional
)
SELECT r.region_level, r.customer_state, r.customer_city,
       CASE WHEN r.gmv_brl IS NOT NULL
            THEN RANK() OVER (PARTITION BY r.region_level ORDER BY r.gmv_brl DESC) END AS gmv_rank,
       r.gmv_brl, ROUND(100.0 * r.gmv_brl / NULLIF(p.gmv_brl, 0), 6) AS gmv_share_pct,
       r.effective_orders, r.buying_customers, r.known_gmv_orders, r.known_gmv_customers,
       ROUND(r.gmv_brl / NULLIF(r.known_gmv_orders, 0), 2) AS avg_order_gmv_brl,
       ROUND(r.gmv_brl / NULLIF(r.known_gmv_customers, 0), 2) AS gmv_per_buying_customer_brl,
       r.measured_delivery_orders, ROUND(r.avg_delivery_days, 2) AS avg_delivery_days,
       r.classifiable_delivery_orders, r.late_orders, ROUND(100.0 * r.late_delivery_rate, 4) AS late_delivery_rate_pct,
       r.scored_orders, ROUND(r.avg_review_score, 4) AS avg_review_score,
       ROUND(p.avg_delivery_days, 2) AS portfolio_avg_delivery_days,
       ROUND(100.0 * p.late_delivery_rate, 4) AS portfolio_late_delivery_rate_pct,
       CASE WHEN r.measured_delivery_orders >= 100 THEN r.avg_delivery_days >= p.avg_delivery_days + 5 END
           AS slow_delivery_alert,
       CASE WHEN r.classifiable_delivery_orders >= 100 THEN r.late_delivery_rate >= p.late_delivery_rate + 0.05 END
           AS late_delivery_alert
FROM regional_rates AS r
CROSS JOIN portfolio AS p
ORDER BY CASE WHEN r.region_level = 'state' THEN 0 ELSE 1 END, r.gmv_brl DESC,
         r.customer_state, r.customer_city;

-- 发布后的独立总账检查。INFO 表示有意保留的覆盖或数据质量观察。
-- @export 数据质量验证.csv
WITH item_base AS (
    SELECT COUNT(*) AS detail_rows,
           COUNT(*) - COUNT(DISTINCT order_id, order_item_id) AS duplicate_rows,
           COUNT(CASE WHEN order_status = 'delivered' THEN 1 END) AS delivered_rows,
           SUM(CASE WHEN order_status = 'delivered' THEN price END) AS item_gmv,
           SUM(CASE WHEN order_status = 'delivered' THEN freight_value END) AS delivered_freight,
           COUNT(CASE WHEN price_quality = 0 THEN 1 END) AS missing_prices,
           COUNT(CASE WHEN price_quality = 2 THEN 1 END) AS invalid_prices,
           COUNT(CASE WHEN freight_quality = 0 THEN 1 END) AS missing_freight,
           COUNT(CASE WHEN freight_quality = 2 THEN 1 END) AS invalid_freight,
           COUNT(CASE WHEN shipping_limit_quality = 0 THEN 1 END) AS missing_ship_by,
           COUNT(CASE WHEN shipping_limit_quality = 2 THEN 1 END) AS invalid_ship_by,
           SUM(CASE WHEN order_status = 'delivered' AND category_id = '__unknown__'
                    THEN price END) AS unknown_category_gmv,
           COUNT(CASE WHEN order_status = 'delivered' AND category_id = '__unknown__'
                      THEN 1 END) AS unknown_category_delivered_rows
    FROM fact_order_items
), order_base AS (
    SELECT SUM(CASE WHEN is_delivered = 1 THEN item_amount END) AS order_gmv,
           SUM(CASE WHEN is_delivered = 1 THEN freight_amount END) AS delivered_freight,
           SUM(CASE WHEN is_delivered = 1 THEN item_count END) AS delivered_rows,
           COUNT(CASE WHEN seller_count > 1 THEN 1 END) AS multi_seller_orders,
           COUNT(CASE WHEN is_delivered = 1 AND seller_count > 1 THEN 1 END) AS delivered_multi_seller_orders
    FROM fact_orders
), joined AS (
    SELECT COUNT(*) AS row_count, COUNT(*) - COUNT(o.order_id) AS order_orphans,
           COUNT(*) - COUNT(p.product_id) AS product_orphans,
           COUNT(*) - COUNT(s.seller_id) AS seller_orphans, COUNT(*) - COUNT(c.category_id) AS category_orphans,
           COUNT(CASE WHEN NOT (i.order_status <=> o.order_status)
                            OR NOT (i.customer_unique_id <=> o.customer_unique_id)
                            OR NOT (i.purchase_date <=> o.purchase_date)
                            OR NOT (i.order_year_month <=> o.order_year_month)
                      THEN 1 END) AS order_attribute_mismatches,
           COUNT(CASE WHEN NOT (i.category_id <=> p.category_id) THEN 1 END) AS product_category_mismatches
    FROM fact_order_items AS i
    LEFT JOIN fact_orders AS o ON o.order_id = i.order_id
    LEFT JOIN dim_products AS p ON p.product_id = i.product_id
    LEFT JOIN dim_sellers AS s ON s.seller_id = i.seller_id
    LEFT JOIN dim_categories AS c ON c.category_id = i.category_id
), item_rollup AS (
    SELECT order_id, COUNT(*) AS item_count,
           CASE WHEN COUNT(price) = COUNT(*) THEN SUM(price) END AS item_amount,
           CASE WHEN COUNT(freight_value) = COUNT(*) THEN SUM(freight_value) END AS freight_amount
    FROM fact_order_items GROUP BY order_id
), order_mismatches AS (
    SELECT COUNT(*) AS bad_orders
    FROM fact_orders AS o LEFT JOIN item_rollup AS i ON i.order_id = o.order_id
    WHERE o.item_count <> COALESCE(i.item_count, 0)
       OR NOT (o.item_amount <=> i.item_amount) OR NOT (o.freight_amount <=> i.freight_amount)
), group_sums AS (
    SELECT
        (SELECT SUM(gmv) FROM (
            SELECT product_id, SUM(price) AS gmv
            FROM fact_order_items WHERE order_status = 'delivered' GROUP BY product_id
        ) AS p) AS product_gmv,
        (SELECT SUM(gmv) FROM (
            SELECT i.category_id, SUM(i.price) AS gmv
            FROM fact_order_items AS i JOIN dim_categories AS c ON c.category_id = i.category_id
            WHERE i.order_status = 'delivered' GROUP BY i.category_id
        ) AS c) AS category_gmv,
        (SELECT SUM(gmv) FROM (
            SELECT i.seller_id, SUM(i.price) AS gmv
            FROM fact_order_items AS i JOIN dim_sellers AS s ON s.seller_id = i.seller_id
            WHERE i.order_status = 'delivered' GROUP BY i.seller_id
        ) AS s) AS seller_gmv
), checks AS (
    SELECT 'item_rows_vs_raw' AS check_name, detail_rows AS actual,
           (SELECT COUNT(*) FROM order_items) AS expected, 1 AS must_match FROM item_base
    UNION ALL SELECT 'duplicate_item_key', duplicate_rows, 0, 1 FROM item_base
    UNION ALL SELECT 'joined_rows_vs_fact', j.row_count, i.detail_rows, 1 FROM joined AS j CROSS JOIN item_base AS i
    UNION ALL SELECT 'orphan_order_lines', order_orphans, 0, 1 FROM joined
    UNION ALL SELECT 'orphan_product_lines', product_orphans, 0, 1 FROM joined
    UNION ALL SELECT 'orphan_seller_lines', seller_orphans, 0, 1 FROM joined
    UNION ALL SELECT 'orphan_category_lines', category_orphans, 0, 1 FROM joined
    UNION ALL SELECT 'fact_order_attribute_mismatches', order_attribute_mismatches, 0, 1 FROM joined
    UNION ALL SELECT 'product_category_mismatches', product_category_mismatches, 0, 1 FROM joined
    UNION ALL SELECT 'per_order_count_price_or_freight_mismatch', bad_orders, 0, 1 FROM order_mismatches
    UNION ALL SELECT 'product_dimension_rows', (SELECT COUNT(*) FROM dim_products), (SELECT COUNT(*) FROM products), 1
    UNION ALL SELECT 'seller_dimension_rows', (SELECT COUNT(*) FROM dim_sellers), (SELECT COUNT(*) FROM sellers), 1
    UNION ALL SELECT 'unknown_category_dimension_rows', COUNT(*), 1, 1 FROM dim_categories WHERE is_unknown = 1
    UNION ALL SELECT 'known_category_rows', COUNT(*), NULL, 0 FROM dim_categories WHERE is_unknown = 0
    UNION ALL SELECT 'named_categories_without_english_translation', COUNT(*), NULL, 0
        FROM dim_categories WHERE is_unknown = 0 AND category_name_en IS NULL
    UNION ALL SELECT 'products_without_source_category', COUNT(*), NULL, 0
        FROM dim_products WHERE category_id = '__unknown__'
    UNION ALL SELECT 'delivered_units_vs_fact_orders', i.delivered_rows, o.delivered_rows, 1
        FROM item_base AS i CROSS JOIN order_base AS o
    UNION ALL SELECT 'delivered_item_gmv_vs_fact_orders_brl', i.item_gmv, o.order_gmv, 1
        FROM item_base AS i CROSS JOIN order_base AS o
    UNION ALL SELECT 'delivered_freight_vs_fact_orders_brl', i.delivered_freight, o.delivered_freight, 1
        FROM item_base AS i CROSS JOIN order_base AS o
    UNION ALL SELECT 'delivered_product_gmv_vs_fact_brl', g.product_gmv, i.item_gmv, 1
        FROM group_sums AS g CROSS JOIN item_base AS i
    UNION ALL SELECT 'delivered_category_gmv_including_unknown_brl', g.category_gmv, i.item_gmv, 1
        FROM group_sums AS g CROSS JOIN item_base AS i
    UNION ALL SELECT 'delivered_seller_gmv_vs_fact_brl', g.seller_gmv, i.item_gmv, 1
        FROM group_sums AS g CROSS JOIN item_base AS i
    UNION ALL SELECT 'delivered_unknown_category_gmv_brl', unknown_category_gmv, NULL, 0 FROM item_base
    UNION ALL SELECT 'delivered_unknown_category_units', unknown_category_delivered_rows, NULL, 0 FROM item_base
    UNION ALL SELECT 'missing_price_lines', missing_prices, NULL, 0 FROM item_base
    UNION ALL SELECT 'invalid_price_lines', invalid_prices, NULL, 0 FROM item_base
    UNION ALL SELECT 'missing_freight_lines', missing_freight, NULL, 0 FROM item_base
    UNION ALL SELECT 'invalid_freight_lines', invalid_freight, NULL, 0 FROM item_base
    UNION ALL SELECT 'missing_shipping_limit_lines', missing_ship_by, NULL, 0 FROM item_base
    UNION ALL SELECT 'invalid_shipping_limit_lines', invalid_ship_by, NULL, 0 FROM item_base
    UNION ALL SELECT 'multi_seller_orders', multi_seller_orders, NULL, 0 FROM order_base
    UNION ALL SELECT 'delivered_multi_seller_orders', delivered_multi_seller_orders, NULL, 0 FROM order_base
)
SELECT check_name, actual, expected,
       CASE WHEN must_match = 0 THEN 'INFO'
            WHEN actual IS NOT NULL AND actual = expected THEN 'PASS' ELSE 'FAIL' END AS status
FROM checks
ORDER BY status DESC, check_name;
