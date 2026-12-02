from pathlib import Path
import logging
import os
import sys

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.types import Text


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
LOG_DIR = BASE_DIR / "reports"
CHUNKSIZE = 3000

TABLES = {
    "olist_orders_dataset.csv": "orders",
    "olist_customers_dataset.csv": "customers",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "olist_geolocation_dataset.csv": "geolocation",
    "product_category_name_translation.csv": "category_translation"
}


class ImportDataError(RuntimeError):
    """Importer errors whose messages contain only local file names or row counts."""


def import_database_url():
    if os.environ.get("OLIST_IMPORT_ALLOW_REPLACE") != "1":
        raise ValueError("原始表导入会覆盖目标表。确认后请设置 OLIST_IMPORT_ALLOW_REPLACE=1。")

    user = os.environ.get("OLIST_IMPORT_MYSQL_USER", "").strip()
    password = os.environ.get("OLIST_IMPORT_MYSQL_PASSWORD", "")
    if not user or not password.strip():
        raise ValueError("请设置 OLIST_IMPORT_MYSQL_USER 和 OLIST_IMPORT_MYSQL_PASSWORD。")

    reader_users = {"olist_bi_reader", "olist_ai_reader"}
    for variable in ("OLIST_BI_MYSQL_USER", "OLIST_AI_MYSQL_USER"):
        reader_users.add(os.environ.get(variable, "").strip().casefold())
    if user.casefold() in reader_users:
        raise ValueError("请使用独立的导入账户。")

    error_message = "OLIST_IMPORT_MYSQL_PORT 必须为 1 至 65535 的整数。"
    try:
        port = int(os.environ.get("OLIST_IMPORT_MYSQL_PORT", "3306"))
    except ValueError:
        raise ValueError(error_message) from None
    if not 1 <= port <= 65535:
        raise ValueError(error_message)

    return URL.create(
        "mysql+pymysql",
        username=user,
        password=password,
        host=os.environ.get("OLIST_IMPORT_MYSQL_HOST", "localhost"),
        port=port,
        database=os.environ.get("OLIST_IMPORT_MYSQL_DATABASE", "ecommerce_analysis"),
        query={"charset": "utf8mb4"},
    )


def import_tables(engine):
    with engine.connect() as conn:
        version = conn.execute(
            text("SELECT VERSION()")
        ).scalar()

        logging.info(f"MySQL连接成功，版本：{version}")

    # 批量导入数据
    summary = []

    for filename, table_name in TABLES.items():

        file_path = RAW_DIR / filename

        if not file_path.exists():
            raise ImportDataError(
                f"找不到文件：{file_path}"
            )

        logging.info(f"开始导入：{filename}")

        # 分批读取，保留原始字段内容
        reader = pd.read_csv(
            file_path,
            encoding="utf-8-sig",
            dtype=str,
            chunksize=CHUNKSIZE,
            keep_default_na=False
        )

        total_rows = 0
        first_chunk = True

        for chunk in reader:

            chunk.columns = [
                str(col).strip()
                for col in chunk.columns
            ]

            # 将空字符串转换为NULL
            chunk = chunk.replace("", None)

            dtype_mapping = {
                col: Text()
                for col in chunk.columns
            }

            chunk.to_sql(
                name=table_name,
                con=engine,
                if_exists="replace" if first_chunk else "append",
                index=False,
                dtype=dtype_mapping,
                chunksize=1000,
                method=None
            )

            total_rows += len(chunk)
            first_chunk = False

            logging.info(
                f"{table_name} 已导入 {total_rows:,} 行"
            )

        # 检查MySQL实际写入的数据量
        with engine.connect() as conn:
            db_rows = conn.execute(
                text(f"SELECT COUNT(*) FROM `{table_name}`")
            ).scalar()

        if total_rows != db_rows:
            raise ImportDataError(
                f"{table_name} 数据不一致："
                f"CSV={total_rows}, MySQL={db_rows}"
            )

        summary.append({
            "数据表": table_name,
            "CSV读取行数": total_rows,
            "MySQL实际行数": db_rows,
            "校验结果": "通过"
        })

        logging.info(
            f"{table_name} 校验通过："
            f"CSV={total_rows:,}，MySQL={db_rows:,}"
        )

        logging.info(
            f"{table_name} 导入完成，共 {total_rows:,} 行"
        )

    # 输出导入汇总
    summary_df = pd.DataFrame(summary)

    summary_path = (
        BASE_DIR / "data" / "output" / "02_MySQL导入汇总.csv"
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    logging.info("=" * 60)
    logging.info("全部数据导入完成")
    logging.info(summary_df.to_string(index=False))
    logging.info(f"汇总文件：{summary_path}")


def main():
    try:
        url = import_database_url()
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[
                logging.FileHandler(LOG_DIR / "mysql_import.log", encoding="utf-8"),
                logging.StreamHandler(),
            ],
        )
        engine = create_engine(url, pool_pre_ping=True, pool_recycle=3600, hide_parameters=True)
        try:
            import_tables(engine)
        finally:
            engine.dispose()
    except ImportDataError as error:
        logging.error("%s", error)
        return 1
    except Exception as error:
        logging.error("MySQL 导入失败（%s）。请检查目标库配置、导入权限和数据文件。", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
