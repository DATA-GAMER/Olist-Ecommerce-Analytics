
import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = ROOT / "artifacts/public_demo/manifest.json"
BUILDER_PATH = ROOT / "scripts/build_public_demo_assets.py"

EXPECTED_SUPPORTED = [
    "BI 首页与经营总览（合成 KPI）",
    "销售订单、州级汇总、支付结构、品类明细（合成 KPI）",
    "数据治理与监控（冻结目录）",
    "AI ModelOff 确定性工具问答与会话证据记录（仅限已接入 BI 工具）",
]

KNOWLEDGE_LIMIT = (
    "BM25、Dense、Hybrid、RRF 知识检索及知识库证据引用"
    "（依赖完整研究版私有知识索引）"
)


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def builder_feature_list(field):
    tree = ast.parse(BUILDER_PATH.read_text(encoding="utf-8"))

    assignment = next(
        (
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "manifest"
                for target in node.targets
            )
            and isinstance(node.value, ast.Dict)
        ),
        None,
    )

    assert assignment is not None, "生成脚本中未找到 manifest 字典"

    for key, value in zip(
        assignment.value.keys,
        assignment.value.values,
    ):
        if isinstance(key, ast.Constant) and key.value == field:
            return ast.literal_eval(value)

    raise AssertionError(f"生成脚本缺少 {field}")


def test_manifest_data_nature_and_privacy_flags():
    manifest = load_manifest()

    assert manifest["data_nature"] == "SYNTHETIC_DEMO"
    assert manifest["real_customer_data"] is False
    assert manifest["real_order_data"] is False
    assert manifest["real_model_weights"] is False


def test_supported_features_match_public_demo_contract():
    manifest = load_manifest()

    assert manifest["supported_features"] == EXPECTED_SUPPORTED


def test_private_knowledge_retrieval_is_explicitly_unsupported():
    manifest = load_manifest()

    supported = "\n".join(manifest["supported_features"])
    unsupported = "\n".join(manifest["unsupported_features"])

    assert KNOWLEDGE_LIMIT in unsupported

    for keyword in (
        "BM25", "Dense", "Hybrid", "RRF",
        "知识库证据引用",
    ):
        assert keyword not in supported

    for keyword in (
        "BM25", "Dense", "Hybrid", "RRF",
        "知识检索", "知识库证据引用",
        "私有知识索引",
    ):
        assert keyword in unsupported


def test_generator_feature_contract_matches_committed_manifest():
    manifest = load_manifest()

    assert (
        builder_feature_list("supported_features")
        == manifest["supported_features"]
    )

    assert (
        builder_feature_list("unsupported_features")
        == manifest["unsupported_features"]
    )


def test_manifest_asset_inventory_has_sha256_metadata():
    manifest = load_manifest()
    files = manifest["files"]

    assert len(files) == 9
    assert manifest["integrity"]["file_count"] == 9
    assert manifest["integrity"]["all_files_have_sha256"] is True

    for name, record in files.items():
        assert record["relative_path"] == (
            f"artifacts/public_demo/data/raw/{name}"
        )

        digest = record["sha256"]
        assert len(digest) == 64
        int(digest, 16)

        assert record["real_olist_history"] is False
