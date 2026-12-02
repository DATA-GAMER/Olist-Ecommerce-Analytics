"""Phase 14 semantic scopes compiled from frozen Phase 13 metadata."""

from functools import lru_cache
from pathlib import Path
import csv
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "artifacts/bi_platform"
ARTIFACTS = ROOT / "artifacts/intelligent_analytics"

METRIC_ALIASES = {
    "gmv": ["商品GMV","商品交易总额","成交总额","sales"],
    "payment": ["支付金额","实付金额","付款金额"],
    "freight": ["运费","运费金额"],
    "orders": ["订单数","订单量","订单笔数","主观察窗订单"],
    "delivered_orders": ["送达订单","已送达订单","有效订单"],
    "items": ["商品件数","商品销量","销量"],
    "customers": ["客户数","客户数量","去重客户","独立客户"],
    "buying_customers": ["购买客户","实际买家","买家","成交客户"],
    "repurchase_rate": ["跨日复购率","历史复购率","复购率"],
    "aov": ["平均订单金额","平均订单商品额"],
    "gmv_per_buyer": ["客单价","每位买家商品额"],
    "late_rate": ["物流逾期率","逾期率","配送逾期"],
    "strict_delivery_late_rate": ["严格履约逾期率","严格物流逾期率","严格口径逾期率"],
    "review_score": ["平均评分","平均评价"],
    "negative_rate": ["负面评价率","差评率"],
    "average_precision": ["平均精度","ap","模型ap"],
    "expected_net_benefit": ["假设净收益","模拟净收益","假设收益"],
    "required_total": ["样本量","实验总样本量"],
}

STATE_NAMES = {
    "AC":"Acre|阿克里","AL":"Alagoas|阿拉戈斯","AP":"Amapá|阿马帕","AM":"Amazonas|亚马孙",
    "BA":"Bahia|巴伊亚","CE":"Ceará|塞阿拉","DF":"Distrito Federal|联邦区|巴西利亚",
    "ES":"Espírito Santo|圣埃斯皮里图","GO":"Goiás|戈亚斯","MA":"Maranhão|马拉尼昂",
    "MT":"Mato Grosso|马托格罗索","MS":"Mato Grosso do Sul|南马托格罗索",
    "MG":"Minas Gerais|米纳斯吉拉斯","PA":"Pará|帕拉","PB":"Paraíba|帕拉伊巴",
    "PR":"Paraná|巴拉那","PE":"Pernambuco|伯南布哥","PI":"Piauí|皮奥伊",
    "RJ":"Rio de Janeiro|里约热内卢|里约","RN":"Rio Grande do Norte|北里奥格兰德",
    "RS":"Rio Grande do Sul|南里奥格兰德","RO":"Rondônia|朗多尼亚","RR":"Roraima|罗赖马",
    "SC":"Santa Catarina|圣卡塔琳娜","SP":"São Paulo|圣保罗",
    "SE":"Sergipe|塞尔希培","TO":"Tocantins|托坎廷斯",
}
CITIES = {"sao paulo":["São Paulo","圣保罗"],"rio de janeiro":["Rio de Janeiro","里约热内卢","里约"],
          "belo horizonte":["Belo Horizonte","贝洛奥里藏特"],"brasilia":["Brasília","巴西利亚"],
          "curitiba":["Curitiba","库里蒂巴"],"salvador":["Salvador","萨尔瓦多"]}
CATEGORY_ZH = {"health_beauty":"健康美容","computers_accessories":"电脑配件","auto":"汽车用品",
               "bed_bath_table":"床品卫浴餐桌","furniture_decor":"家具装饰","sports_leisure":"运动休闲",
               "housewares":"家居用品","watches_gifts":"钟表礼品","telephony":"电话通讯","toys":"玩具"}
PUBLIC_FACTS = {"fact_orders","fact_order_items","dim_products","dim_sellers","dim_categories","fact_category_competition"}
RULES = [
    {"left":"fact_order_items","right":"fact_orders","keys":["order_id"],"cardinality":"many_to_one",
     "allowed":True,"constraint":"商品粒度关联订单属性可保留商品金额。汇总订单金额前把明细聚合到订单粒度。"},
    {"left":"fact_order_items","right":"dim_products","keys":["product_id"],"cardinality":"many_to_one",
     "allowed":True,"constraint":"商品主键唯一，未知品类需保留。"},
    {"left":"fact_order_items","right":"dim_sellers","keys":["seller_id"],"cardinality":"many_to_one",
     "allowed":True,"constraint":"商家主键唯一，多商家订单的订单量需要去重。"},
    {"left":"fact_order_items","right":"dim_categories","keys":["category_id"],"cardinality":"many_to_one",
     "allowed":True,"constraint":"冻结品类维度须使用 category_id。"},
    {"left":"fact_orders","right":"order_payments","keys":["order_id"],"cardinality":"one_to_many",
     "allowed":False,"constraint":"支付和订单明细不可直接连接。汇总支付须先按订单聚合，优先使用指标 API。"},
    {"left":"fact_orders","right":"fact_customer_behavior","keys":["customer_unique_id"],"cardinality":"many_to_one",
     "allowed":False,"constraint":"客户快照观察窗与订单窗不可混用，使用已验证的分群工具。"},
]


def load(name):
    return json.loads((FROZEN / (name+".json")).read_text(encoding="utf-8-sig"))


def normalized(text):
    return unicodedata.normalize("NFKC",text).casefold()


def tokens(text):
    for part in re.findall(r"[a-z0-9_]+(?:[.-][a-z0-9_]+)*%?|[\u3400-\u9fff]+",normalized(text)):
        if "\u3400" <= part[0] <= "\u9fff":
            if len(part)==1:
                yield part
            else:
                yield from (part[i:i+2] for i in range(len(part)-1))
        else:
            yield part
            if "_" in part:
                yield from part.split("_")


def match_alias(text, alias):
    a=normalized(alias)
    return bool(re.search(r"(?<![a-z0-9_])"+re.escape(a)+r"(?![a-z0-9_])",text)) if a.isascii() else a in text


@lru_cache(maxsize=1)
def catalogs():
    schema=[]
    evidence=load("evidence_catalog")
    phase_versions={row["phase"]:row["release_version"] or row["research_version"] for row in evidence}
    for row in load("schema_catalog")["tables"]:
        name=row["table"]
        column_names={c["name"] for c in row["fields"]}
        schema.append({
            **row,"table_name":name,"source_phase":row["stage"],"table_description":f"{name} · {row['grain']}",
            "source_version":row["source_version"] or phase_versions.get(row["stage"]) or "phase%02d_frozen_catalog"%row["stage"],
            "join_keys":row["business_join_keys"],"columns":row["fields"],
            "allowed_filters":sorted(column_names & {"purchase_date","purchase_month","customer_state","seller_state","category_id","order_status","scope"}),
            "date_semantics":{c:"下单日期" if c=="purchase_date" else "下单月份" if c=="purchase_month" else "含首尾；遵守被冻结来源口径" for c in sorted(column_names & {"purchase_date","purchase_month","scope"})},
            "sensitive_fields":[c for c in sorted(column_names) if re.search(r"(?:customer|order|review|seller|product)_id$|customer_unique_id|(?:name|email|phone|address|zip_code|review_comment)(?:_|$)",c) and c!="category_name_english"],
            "query_permissions":"CANDIDATE_ONLY_SUBJECT_TO_SQL_POLICY" if name in PUBLIC_FACTS else "CATALOG_ONLY",
            "business_constraints":[r["constraint"] for r in RULES if name in {r["left"],r["right"]}],
        })
    metrics=load("metric_catalog")
    by_key={r["metric_id"]:r for r in metrics}
    supplemental=[
        {**by_key["orders"],"metric_id":"delivered_orders","name_zh":"已送达订单","name_en":"Delivered orders","definition":"订单状态为 delivered 的去重订单数","formula":"COUNT(DISTINCT order_id) WHERE order_status = delivered"},
        {**by_key["customers"],"metric_id":"buying_customers","name_zh":"购买客户","name_en":"Purchasing customers","definition":"至少一笔已送达订单的去重客户","formula":"COUNT(DISTINCT customer_unique_id) WHERE order_status = delivered"},
        {**by_key["late_rate"],"metric_id":"strict_delivery_late_rate","name_zh":"严格履约逾期率","name_en":"Strict delivery late rate","definition":"按冻结严格履约分母，仅含已送达且签收和预计日期可判断的订单","formula":"late_orders / classifiable_delivery_orders","source_version":"phase08_strict","filters":[]},
    ]
    metrics=[{**row,"aliases":list(dict.fromkeys([row["metric_id"],row["name_zh"],row["name_en"],*METRIC_ALIASES.get(row["metric_id"],[])])),
              "aggregation_rule":row.get("usage_limit")} for row in [*metrics,*supplemental]]
    with (ROOT/"data/raw/product_category_name_translation.csv").open(encoding="utf-8-sig",newline="") as stream:
        categories=[{"category_id":r["product_category_name"],"english":r["product_category_name_english"],
                     "chinese":CATEGORY_ZH.get(r["product_category_name_english"])} for r in csv.DictReader(stream)]
    entities={"states":{k:v.split("|") for k,v in STATE_NAMES.items()},"cities":CITIES,"categories":categories,
              "orders":{"delivered":"已送达","shipped":"已发货","canceled":"取消","unavailable":"无法供货","invoiced":"已开票",
                        "processing":"处理中","created":"已创建","approved":"已批准"},
              "rfm_segments":{"source":"Phase 05 已冻结分层目录","tool":"analyze_customer_segment"},
              "seller_segments":{"source":"Phase 07 冻结分层","allowed_tool":"query_seller_risk"},
              "logistics_scenarios":{"T0":"下单时","T1":"审核完成","T2":"交承运商"},
              "repurchase_scenarios":{"U0":"首购日结束","U1":"首购日订单最早可核实签收","U2":"首购日订单最早可核实签收后 7 天"},
              "strategies":{"rule":"简单规则","milp_base":"基准优化","milp_robust":"稳健优化"},
              "experiments":{"A":"客户触达","B":"客户分层投放","C":"物流线路","D":"商家干预"},
              "models":["Dummy","LightGBM","LogisticRegression","XGBoost"]}
    return {"schema":schema,"metrics":metrics,"entities":entities,"join_graph":RULES,"schema_basis":"Phase 13 frozen DDL"}


def resolve_metrics(question):
    question=normalized(question)
    matches=[(max((len(alias) for alias in row["aliases"] if match_alias(question,alias)),default=0),row) for row in catalogs()["metrics"]]
    return [row for length,row in sorted(matches,key=lambda pair:-pair[0]) if length]


def schema_link(question,top_k=4,mode="keyword"):
    core=[row for row in catalogs()["schema"] if row["query_permissions"]!="CATALOG_ONLY"]
    if mode=="full":
        return list(catalogs()["schema"])
    if mode in {"dense","hybrid"}:
        from .knowledge import schema_semantic_rank
        return schema_semantic_rank(question,core,top_k,mode)
    if mode!="keyword":
        raise ValueError("Unknown schema linking mode")
    query=set(tokens(question))
    metric_sources=" ".join(row["source_table"] or "" for row in resolve_metrics(question))
    def ranking(row):
        shape=" ".join([row["table_name"],row["grain"],*(col["name"] for col in row["columns"]),*row["business_constraints"]])
        return 7*(row["table_name"] in metric_sources)+len(query.intersection(tokens(shape)))
    return sorted(core,key=lambda row:(-ranking(row),row["table_name"]))[:top_k]


def write_catalogs():
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    for label,contents in catalogs().items():
        (ARTIFACTS/f"{label}_catalog.json").write_text(json.dumps(contents,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
