
from pathlib import Path
import pandas as pd

# ==============================
# 1. 路径配置
# ==============================
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"

FILES = [
    "olist_orders_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv"
]

# ==============================
# 2. 检查文件
# ==============================
print("=" * 65)
print("Olist 电商数据集完整性检查")
print("=" * 65)

missing_files = []

for filename in FILES:
    path = RAW_DIR / filename

    if not path.exists():
        print(f"[缺失] {filename}")
        missing_files.append(filename)
    else:
        print(f"[存在] {filename}")

if missing_files:
    raise FileNotFoundError(
        f"缺少 {len(missing_files)} 个文件，请检查数据目录。"
    )

# ==============================
# 3. 数据基本信息
# ==============================
results = []

for filename in FILES:

    path = RAW_DIR / filename

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False
    )

    result = {
        "文件名": filename,
        "数据行数": len(df),
        "字段数量": len(df.columns),
        "缺失单元格数": int(df.isna().sum().sum()),
        "完全重复行数": int(df.duplicated().sum()),
        "文件大小MB": round(
            path.stat().st_size / 1024**2, 2
        )
    }

    results.append(result)

    print("\n" + "-" * 65)
    print(f"文件：{filename}")
    print(f"行数：{len(df):,}")
    print(f"字段数：{len(df.columns)}")
    print(f"字段：{df.columns.tolist()}")
    print(f"缺失单元格：{result['缺失单元格数']:,}")
    print(f"完全重复行：{result['完全重复行数']:,}")

# ==============================
# 4. 汇总报告
# ==============================
summary = pd.DataFrame(results)

output_path = BASE_DIR / "data" / "output"
output_path.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    output_path / "01_数据基本信息.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("数据检查完成")
print(summary.to_string(index=False))
print(f"\n报告保存位置：{output_path}")
