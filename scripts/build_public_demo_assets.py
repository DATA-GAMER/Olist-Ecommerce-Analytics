"""Generate the synthetic public demo asset set. No real customer data is read."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/public_demo"
RAW = OUT / "data/raw"
SEED = 20261130
STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "PE"]
CATEGORIES = ["beleza_saude", "cama_mesa_banho", "esporte_lazer", "informatica_acessorios",
              "moveis_decoracao", "relogios_presentes", "utilidades_domesticas", "telefonia",
              "brinquedos", "perfumaria"]


def ident(kind, number):
    return sha256(f"phase16.4-public-demo:{kind}:{number}".encode()).hexdigest()[:32]


def write_csv(name, frame):
    target = RAW / name
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8-sig")
    digest = sha256(target.read_bytes()).hexdigest()
    return {
        "relative_path": f"artifacts/public_demo/data/raw/{name}",
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "sha256": digest,
        "data_nature": "SYNTHETIC_DEMO",
        "source": "fixed-seed synthetic generator",
        "real_olist_history": False,
    }


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing public demo assets: {OUT}")
    rng = np.random.default_rng(SEED)
    RAW.mkdir(parents=True)

    n_orders, n_customers, n_products, n_sellers = 1200, 400, 120, 45
    start, end = datetime(2017, 1, 1), datetime(2018, 7, 31)
    order_ids = [ident("order", i) for i in range(n_orders)]
    customer_ids = [ident("customer", i) for i in range(n_customers)]
    customer_unique = [ident("customer_unique", i) for i in range(n_customers)]
    product_ids = [ident("product", i) for i in range(n_products)]
    seller_ids = [ident("seller", i) for i in range(n_sellers)]

    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "customer_unique_id": customer_unique,
        "customer_state": rng.choice(STATES, n_customers),
        "customer_city": [f"synthetic_city_{i % 35}" for i in range(n_customers)],
    })
    products = pd.DataFrame({
        "product_id": product_ids,
        "product_category_name": rng.choice(CATEGORIES, n_products),
    })
    sellers = pd.DataFrame({
        "seller_id": seller_ids,
        "seller_zip_code_prefix": [f"{i % 90000 + 10000}" for i in range(n_sellers)],
        "seller_city": [f"synthetic_city_{i % 25}" for i in range(n_sellers)],
        "seller_state": rng.choice(STATES, n_sellers),
    })
    translation = pd.DataFrame({
        "product_category_name": CATEGORIES,
        "product_category_name_english": [name.replace("_", " ") for name in CATEGORIES],
    })

    purchase = [start + timedelta(days=float(rng.integers(0, (end - start).days + 1))) for _ in range(n_orders)]
    statuses = rng.choice(["delivered", "canceled", "shipped"], n_orders, p=[.88, .07, .05])
    customer_for_order = rng.integers(0, n_customers, n_orders)
    orders = pd.DataFrame({
        "order_id": order_ids,
        "customer_id": [customer_ids[i] for i in customer_for_order],
        "order_status": statuses,
        "order_purchase_timestamp": [value.isoformat(sep=" ") for value in purchase],
        "order_delivered_customer_date": [
            (value + timedelta(days=float(rng.integers(1, 25)))).isoformat(sep=" ") if status == "delivered" else ""
            for value, status in zip(purchase, statuses)
        ],
        "order_estimated_delivery_date": [
            (value + timedelta(days=float(rng.integers(5, 30)))).isoformat(sep=" ") for value in purchase
        ],
    })

    item_rows = []
    payment_rows = []
    review_rows = []
    for i, (order_id, order_date, status) in enumerate(zip(order_ids, purchase, statuses)):
        line_count = int(rng.integers(1, 4))
        total = 0.0
        for line in range(line_count):
            price = round(float(rng.uniform(20, 420)), 2)
            freight = round(float(rng.uniform(5, 55)), 2)
            total += price + freight
            item_rows.append({
                "order_id": order_id,
                "order_item_id": line + 1,
                "product_id": product_ids[int(rng.integers(0, n_products))],
                "seller_id": seller_ids[int(rng.integers(0, n_sellers))],
                "price": price,
                "freight_value": freight,
            })
        payment_rows.append({
            "order_id": order_id,
            "payment_type": str(rng.choice(["credit_card", "boleto", "voucher"])),
            "payment_installments": int(rng.integers(1, 7)),
            "payment_value": round(total, 2),
        })
        if status == "delivered":
            review_rows.append({"order_id": order_id, "review_score": int(rng.integers(1, 6))})

    items = pd.DataFrame(item_rows)
    payments = pd.DataFrame(payment_rows)
    reviews = pd.DataFrame(review_rows)
    files = {
        "olist_orders_dataset.csv": write_csv("olist_orders_dataset.csv", orders),
        "olist_customers_dataset.csv": write_csv("olist_customers_dataset.csv", customers),
        "olist_order_items_dataset.csv": write_csv("olist_order_items_dataset.csv", items),
        "olist_order_payments_dataset.csv": write_csv("olist_order_payments_dataset.csv", payments),
        "olist_order_reviews_dataset.csv": write_csv("olist_order_reviews_dataset.csv", reviews),
        "olist_products_dataset.csv": write_csv("olist_products_dataset.csv", products),
        "olist_sellers_dataset.csv": write_csv("olist_sellers_dataset.csv", sellers),
        "product_category_name_translation.csv": write_csv("product_category_name_translation.csv", translation),
    }
    geolocation = RAW / "olist_geolocation_dataset.csv"
    geolocation.write_text("geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,geolocation_state\n",
                           encoding="utf-8")
    files["olist_geolocation_dataset.csv"] = {
        "relative_path": "artifacts/public_demo/data/raw/olist_geolocation_dataset.csv",
        "rows": 0, "columns": ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
                               "geolocation_city", "geolocation_state"],
        "sha256": sha256(geolocation.read_bytes()).hexdigest(),
        "data_nature": "SYNTHETIC_DEMO_HEADER_ONLY", "source": "fixed schema, no rows", "real_olist_history": False,
    }

    manifest = {
        "asset_version": "v1.0.1-rc1-public-demo",
        "generated_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "scripts/build_public_demo_assets.py",
        "seed": SEED,
        "data_nature": "SYNTHETIC_DEMO",
        "notice": "合成公开演示数据，不是真实 Olist 历史经营结果。",
        "real_customer_data": False,
        "real_order_data": False,
        "real_model_weights": False,

        "supported_features": [
            "BI 首页与经营总览（合成 KPI）",
            "销售订单、州级汇总、支付结构、品类明细（合成 KPI）",
            "数据治理与监控（冻结目录）",
            "AI ModelOff 确定性工具问答与会话证据记录（仅限已接入 BI 工具）",
        ],
        "unsupported_features": [
            "BM25、Dense、Hybrid、RRF 知识检索及知识库证据引用（依赖完整研究版私有知识索引）",
            "RFM、留存、复购、商家、物流、客户体验等真实冻结研究页",
            "策略模拟、资源优化、实验样本量等依赖真实业务参数的页面",
            "正式 MySQL、本地 LLM、完整研究资产与历史模型",
        ],

        "files": files,
        "integrity": {
            "all_files_have_sha256": all(bool(row["sha256"]) for row in files.values()),
            "file_count": len(files),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Public Demo Assets\n\n"
        "This directory contains only fixed-seed synthetic data. It is not real Olist history.\n"
        "The public demo supports BI overview/sales/governance and AI ModelOff deterministic questions.\n"
        "RFM, retention, repurchase, seller, logistics, experience, strategy and model pages require the private full research assets.\n",
        encoding="utf-8",
    )
    print(json.dumps({"asset_version": manifest["asset_version"], "files": len(files),
                      "rows": sum(row["rows"] for row in files.values())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
