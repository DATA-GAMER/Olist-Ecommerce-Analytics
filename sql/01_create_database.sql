
-- ============================================================
-- 项目名称：Olist 电商用户行为与经营数据分析
-- 文件名称：01_create_database.sql
-- 数据库环境：MySQL 8.0+
-- 功能：创建数据库、设置字符集、检查数据库环境
--
-- 执行说明：
-- 1. 首次部署项目时执行
-- 2. 已存在的数据库不会被删除或覆盖
-- 3. 不会删除或修改已有业务数据表
-- ============================================================


-- ============================================================
-- 01. 查看MySQL版本
-- ============================================================

SELECT
    VERSION() AS mysql_version,
    CURRENT_USER() AS current_user,
    NOW() AS current_time;


-- ============================================================
-- 02. 创建项目数据库
-- ============================================================

CREATE DATABASE IF NOT EXISTS ecommerce_analysis
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_unicode_ci;


-- ============================================================
-- 03. 选择项目数据库
-- ============================================================

USE ecommerce_analysis;


-- ============================================================
-- 04. 验证当前数据库
-- ============================================================

SELECT
    DATABASE() AS current_database;


-- ============================================================
-- 05. 检查数据库字符集与排序规则
-- ============================================================

SELECT
    SCHEMA_NAME AS database_name,
    DEFAULT_CHARACTER_SET_NAME AS character_set,
    DEFAULT_COLLATION_NAME AS collation_name
FROM information_schema.SCHEMATA
WHERE SCHEMA_NAME = 'ecommerce_analysis';


-- ============================================================
-- 06. 查看现有数据表
-- ============================================================

SHOW TABLES;


-- ============================================================
-- 07. 查看数据库表结构信息
-- ============================================================

SELECT
    TABLE_NAME AS table_name,
    COLUMN_NAME AS column_name,
    DATA_TYPE AS data_type,
    IS_NULLABLE AS is_nullable,
    COLUMN_KEY AS column_key
FROM information_schema.COLUMNS
WHERE TABLE_SCHEMA = 'ecommerce_analysis'
ORDER BY TABLE_NAME, ORDINAL_POSITION;


-- ============================================================
-- 08. 查看各表存储情况
-- 注意：TABLE_ROWS是估算值，不代表精确行数
-- ============================================================

SELECT
    TABLE_NAME AS table_name,
    TABLE_ROWS AS estimated_rows,
    ROUND(
        DATA_LENGTH / 1024 / 1024,
        2
    ) AS data_size_mb,
    ROUND(
        INDEX_LENGTH / 1024 / 1024,
        2
    ) AS index_size_mb
FROM information_schema.TABLES
WHERE TABLE_SCHEMA = 'ecommerce_analysis'
  AND TABLE_TYPE = 'BASE TABLE'
ORDER BY TABLE_NAME;


-- ============================================================
-- 09. 查看数据库字符集配置
-- ============================================================

SHOW VARIABLES LIKE 'character_set_database';

SHOW VARIABLES LIKE 'collation_database';


-- ============================================================
-- 10. 环境初始化完成
-- ============================================================

SELECT
    'ecommerce_analysis' AS project_database,
    VERSION() AS mysql_version,
    'Database initialization completed' AS status;
