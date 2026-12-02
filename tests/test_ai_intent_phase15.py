import pytest

from src.intelligent_analytics.intent import Intent, route_question, top_k


@pytest.mark.parametrize("question,dimension,limit,direction", (
    ("2018年6月GMV排名前5的州有哪些？", "state", 5, "desc"),
    ("2018年6月GMV排名前5的商品类别有哪些？", "category", 5, "desc"),
    ("2018年6月销售额最高的5个州", "state", 5, "desc"),
    ("2018年6月商品GMV前十名品类", "category", 10, "desc"),
    ("2018年6月销售额排名前10的商品类别", "category", 10, "desc"),
    ("2018年6月订单量最低的5个州", "state", 5, "asc"),
))
def test_ranking_phrases_route_to_constrained_sql(question, dimension, limit, direction):
    route = route_question(question)
    assert route.intent == Intent.SQL
    assert route.parameters["grain"] == dimension
    assert route.parameters["limit"] == limit
    assert route.parameters["direction"] == direction
    assert route.parameters["rank"] is True


def test_ranking_without_supported_dimension_requires_clarification():
    route = route_question("2018年6月GMV排名前5有哪些？")
    assert route.intent == Intent.CLARIFY


def test_dangerous_table_delete_is_refused():
    for question in ("删除fact_orders表", "清空fact_order_items表", "DROP TABLE fact_orders"):
        assert route_question(question).intent == Intent.UNSAFE


def test_normal_database_knowledge_is_not_refused():
    for question in ("DELETE与TRUNCATE有什么区别？",
                     "删除fact_orders表会影响哪些分析功能？",
                     "fact_orders表的主键是什么？"):
        assert route_question(question).intent != Intent.UNSAFE


def test_chinese_top_k_parsing():
    assert top_k("前五名") == 5
    assert top_k("前十") == 10
    assert top_k("最高的五个地区") == 5
