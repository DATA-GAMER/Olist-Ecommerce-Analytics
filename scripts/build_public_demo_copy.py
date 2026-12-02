"""Create a clean public-demo copy with synthetic data only."""

import shutil
from pathlib import Path


SRC = Path(__file__).resolve().parents[2] / "Ecommerce_Analysis_Phase16_4"
EVIDENCE = Path(__file__).resolve().parents[2] / "Ecommerce_Analysis_Phase16_3"
DST = Path(__file__).resolve().parents[2] / "Ecommerce_Analysis_Phase16_4_public_v2"


def copy_tree(relative):
    source = SRC / relative
    target = DST / relative
    if target.exists():
        raise SystemExit(f"Refusing to overwrite: {target}")
    shutil.copytree(source, target)


def main():
    if DST.exists():
        raise SystemExit(f"Refusing to overwrite: {DST}")
    DST.mkdir(parents=True)
    for name in ("app", "backend", "src", "scripts", "config", "sql", "tests", "docs"):
        copy_tree(name)
    for name in ("main.py", "README.md", ".gitignore", "requirements-lock.txt", "requirements-ai.txt",
                 "requirements-bi.txt", "requirements-ci.txt"):
        shutil.copy2(SRC / name, DST / name)
    for name in ("bi_platform", "business_strategy", "customer_repurchase_ml",
                 "logistics_ml", "customer_experience", "public_demo"):
        source = SRC / "artifacts" / name
        if source.exists():
            shutil.copytree(source, DST / "artifacts" / name)
    ai = DST / "artifacts/intelligent_analytics"
    ai.mkdir(parents=True)
    for name in ("manifest.json", "entities_catalog.json", "metrics_catalog.json", "join_graph_catalog.json",
                 "schema_catalog.json", "schema_basis_catalog.json", "sql_policy_manifest.json",
                 "model_manifest.json", "retrieval_evaluation.json", "deterministic_routing_evaluation.json"):
        source = SRC / "artifacts/intelligent_analytics" / name
        if source.is_file():
            shutil.copy2(source, ai / name)
    shutil.copytree(SRC / "artifacts/intelligent_analytics/knowledge_index", ai / "knowledge_index")
    (DST / "data/raw").mkdir(parents=True)
    for source in (SRC / "artifacts/public_demo/data/raw").glob("*.csv"):
        shutil.copy2(source, DST / "data/raw" / source.name)
    (DST / "data/output").mkdir(parents=True)
    for relative in ("11_customer_repurchase_ml_database_verification.json",
                     "12_business_strategy_database_verification.json",
                     "13_bi_platform_verification_mysql.csv",
                     "15_project_final_report.md"):
        source = EVIDENCE / "reports" / relative
        target = DST / "reports" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for source in (EVIDENCE / "reports").glob("0[3-9]_*.md"):
        target = DST / "reports" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for source in (EVIDENCE / "reports").glob("1[0-3]_*.md"):
        target = DST / "reports" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    receipt = EVIDENCE / "reports/bi_runs/s13_1.0.1/MYSQL/20261127_100903_8832673/verification.csv"
    if receipt.is_file():
        target = DST / "reports/bi_runs/s13_1.0.1/MYSQL/20261127_100903_8832673/verification.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(receipt, target)
    (DST / "reports/phase16_4").mkdir(parents=True, exist_ok=True)
    (DST / "PUBLIC_DEMO.md").write_text(
        "# Public Demo\n\n"
        "This copy uses fixed-seed synthetic data from `artifacts/public_demo`.\n"
        "It does not contain real customer data, the historical ZIP, model weights, or formal MySQL credentials.\n"
        "It supports BI overview/sales/governance and AI ModelOff deterministic questions; other frozen research pages "
        "require the private full research assets and are reported as missing assets.\n",
        encoding="utf-8",
    )
    print(DST)


if __name__ == "__main__":
    main()
