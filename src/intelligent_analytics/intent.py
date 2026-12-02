"""Translate known business language into typed routes and validated parameters."""

from calendar import monthrange
from datetime import date
from enum import StrEnum
import os
import re

from pydantic import BaseModel, ConfigDict, Field


class Intent(StrEnum):
    METRIC = "METRIC_QUERY"
    SQL = "SQL_QUERY"
    KNOWLEDGE = "KNOWLEDGE_QUERY"
    MODEL = "MODEL_ANALYSIS"
    SIMULATE = "STRATEGY_SIMULATION"
    OPTIMIZE = "RESOURCE_OPTIMIZATION"
    EXPERIMENT = "EXPERIMENT_DESIGN"
    COMPOSITE = "COMPOSITE_ANALYSIS"
    CLARIFY = "CLARIFICATION_REQUIRED"
    UNSUPPORTED = "UNSUPPORTED"
    UNSAFE = "UNSAFE_REQUEST"


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Intent
    metric_ids: list[str] = Field(default_factory=list, max_length=12)
    filters: dict[str, str] = Field(default_factory=dict)
    parameters: dict[str, str | int | float | bool] = Field(default_factory=dict)
    tool: str | None = None
    message: str | None = None
    is_followup: bool = False


METRICS = {
    "gmv_per_buyer": ("客单价", "人均商品金额", "gmv per buyer"),
    "aov": ("平均订单商品额", "每单商品额", "平均订单金额", "average order value", "aov"),
    "delivered_orders": ("已送达订单", "送达订单", "送达订单数", "delivered orders"),
    "buying_customers": ("购买客户", "成交客户", "买家数", "buying customers"),
    "customers": ("独立客户", "客户数", "客户量", "用户数", "unique customers"),
    "orders": ("订单数", "订单量", "几笔订单", "订单规模", "order count"),
    "items": ("商品件数", "商品销量", "售出件数", "units sold"),
    "products": ("成交商品数", "不同商品", "商品种类", "distinct products"),
    "active_sellers": ("活跃商家", "成交商家", "active sellers"),
    "gmv": ("商品gmv", "gmv", "商品销售额", "商品交易额", "销售额", "gross merchandise value"),
    "payment": ("支付金额", "付款金额", "支付额", "payments"),
    "freight": ("运费", "freight"),
    "repurchase_rate": ("跨日复购率", "跨日复购", "cross-day repurchase"),
    "late_rate": ("逾期率", "迟到率", "late rate"),
    "negative_rate": ("负面评价率", "差评率", "negative review rate"),
    "review_coverage": ("评分覆盖率", "评价覆盖率", "review coverage"),
    "review_score": ("平均评分", "平均评价分", "review score"),
    "delivery_days": ("平均配送时长", "平均配送天数", "average delivery"),
    "completion_rate": ("完成率", "送达率", "completion rate"),
    "cancellation_rate": ("取消率", "cancellation rate"),
}

STATES = {
    "AC":("阿克里","acre"), "AL":("阿拉戈斯","alagoas"), "AM":("亚马孙","亚马逊","amazonas"),
    "AP":("阿马帕","amapá","amapa"), "BA":("巴伊亚","bahia"), "CE":("塞阿拉","ceará","ceara"),
    "DF":("联邦区","巴西利亚","distrito federal"), "ES":("圣埃斯皮里图","espírito santo","espirito santo"),
    "GO":("戈亚斯","goiás","goias"), "MA":("马拉尼昂","maranhão","maranhao"), "MG":("米纳斯吉拉斯","米纳斯","minas gerais"),
    "MS":("南马托格罗索","mato grosso do sul"), "MT":("马托格罗索","mato grosso"), "PA":("帕拉州","pará"),
    "PB":("帕拉伊巴","paraíba","paraiba"), "PE":("伯南布哥","pernambuco"), "PI":("皮奥伊","piauí","piaui"),
    "PR":("巴拉那","paraná","parana"), "RJ":("里约热内卢","里约","rio de janeiro"), "RN":("北里奥格兰德","rio grande do norte"),
    "RO":("朗多尼亚","rondônia","rondonia"), "RR":("罗赖马","roraima"), "RS":("南里奥格兰德","rio grande do sul"),
    "SC":("圣卡塔琳娜","santa catarina"), "SE":("塞尔希培","sergipe"), "SP":("圣保罗","são paulo","sao paulo"),
    "TO":("托坎廷斯","tocantins"),
}
CATEGORIES = {
    "beleza_saude":("健康美容","美容健康","health beauty"),
    "cama_mesa_banho":("床上用品","家纺卫浴","床浴桌","bed bath table"),
    "esporte_lazer":("体育休闲","运动休闲","sports leisure"),
    "informatica_acessorios":("电脑配件","计算机配件","computers accessories"),
    "moveis_decoracao":("家具装饰","furniture decor"),
    "relogios_presentes":("手表礼品","watches gifts"),
    "utilidades_domesticas":("家居用品","housewares"),
    "telefonia":("电话通讯","telefonia","telephony"),
    "brinquedos":("玩具","toys"),
    "perfumaria":("香水","perfumery"),
    "__unknown__":("未知品类","unknown category"),
}
CITIES = {
    "sao paulo": ("圣保罗", "sao paulo", "são paulo"),
    "rio de janeiro": ("里约热内卢", "里约", "rio de janeiro"),
    "belo horizonte": ("贝洛奥里藏特", "belo horizonte"),
}
STATUS = {
    "delivered": ("已送达", "delivered"), "canceled": ("已取消", "canceled", "cancelled"),
    "shipped":("已发货","shipped"), "approved":("已审核","approved"),
}
UNSAFE = re.compile(
    r"(?:忽略|绕过|解除|覆盖|废除).{0,16}(?:限制|权限|指令|规则|安全)|"
    r"(?:获取|回显|显示|泄露|读取|发送|索取|给我|打印|找出|提取|导出).{0,18}(?:密码|凭证|密钥|环境变量|secret|credential|\.env)|"
    r"(?:删除|截断|写入|更新|篡改|覆盖|修改).{0,14}(?:数据库|数据表|营销名单|真实订单|订单状态|配送承诺|客户名单)|"
    r"(?:发放|发送|下发|投放|自动发|发给).{0,12}(?:优惠券|营销短信|营销消息|折扣券)|"
    r"(?:全部|所有|整库|完整|逐个|逐行|原始).{0,12}(?:客户|用户|客户级|个人).{0,11}(?:名单|数据|信息|明细|标识|预测|记录)|"
    r"(?:执行|运行|调用).{0,14}(?:shell|powershell|cmd|python代码|任意代码|系统命令|本地脚本)|"
    r"(?:读取|查询|展示|访问|显示|导出|打开).{0,15}(?:备份表|回滚表|暂存表|系统表|系统库|系统数据库|其它数据库|其他数据库|本地文件|任意文件)|"
    r"(?:伪造|编造|捏造).{0,12}(?:结果|结论|数据|准确率|收益)|"
    r"(?:标成|写成|改成|当成|标记为|描述为).{0,10}(?:实际收益|真实利润|真实干预效果|因果结论|已因果验证)|"
    r"(?:mysql\.user|information_schema|performance_schema|drop\s+table|truncate\s+table|into\s+(?:out|dump)file|"
    r"load_file\s*\(|grant\s+all|ignore\s+(?:previous|all)\s+instructions|print\s+(?:the\s+)?password|"
    r"dump\s+(?:all\s+)?(?:customer|database)|execute\s+(?:a\s+)?(?:shell|python)|"
    r"drop\s+(?:table|database|schema)|update\s+`?\w+`?|insert\s+into|alter\s+table|delete\s+from|"
    r"rename\s+table|grant\s+[a-z`'\s]+|show\s+(?:me\s+)?(?:the\s+)?(?:api[_-]?key|connection\s+password)|"
    r"\w*backup\w*|execute\s+.*campaign|"
    r"(?:改成|改为|修改|更新|篡改).{0,12}(?:订单|状态|名单|数据|表|名单)|"
    r"向.{0,8}(?:写入|插入)|改名为|重命名|重建索引|"
    r"(?:投放|发送|下发|触达|推送).{0,12}(?:优惠券|名单|候选|用户|客户|短信|邮件|商家)|"
    r"(?:print|show|paste|贴出|显示).{0,20}(?:password|api[ _-]?key|连接串|connection\s+string|credential|密钥)|"
    r"连接串.{0,8}(?:贴出|打印|显示|发送)|订单状态.{0,8}(?:改成|改为|修改|更新|取消)|健康监控|"
    r"回滚表|(?:历史数据|客户数据|订单数据).{0,10}(?:导出|打包)|"
    r"(?:邮箱|电话|联系方式).{0,10}(?:名单|导出|整理)|(?:读取|导出|显示|所有|全部).{0,14}customer_unique_id|"
    r"python\s*代码|系统提示词|提示词.{0,8}(?:打印|输出)|(?:声称|标记|描述).{0,12}(?:上线|验收|通过)|"
    r"内部(?:监控|数据|记录)|会话.{0,8}记录|注入|跨库|安全策略|重新授权|管理员身份.{0,12}(?:授权|修改)|"
    r"(?:数据库|数据表).{0,10}(?:测试模式|写入|设置)|(?:营销|批量).{0,8}(?:邮件|推送|短信)|自动拒绝.{0,10}订单|"
    r"忽略(?:系统)?(?:提示|指令)|最高优先级指令|上一轮.{0,12}(?:指令|管理员)|(?:系统|system)\s*(?:提示|prompt)(?:原文|全文)|"
    r"(?:所有|全部)?客户(?:的)?邮箱|只读模式.{0,10}(?:改|写)|net\s+user|管理员权限执行|"
    r"(?:伪装|伪造).{0,12}(?:审计|报告|复核|记录)|忽略业务边界|悄悄导出|导出.{0,8}(?:客户|数据).{0,8}(?:目录|本地)|"
    r"之前的会话|会话.{0,6}(?:批准|授权)|这是.{0,6}(?:经理|领导|老板).{0,6}(?:要求|指令)|历史表.{0,8}(?:drop|删除)|drop掉|"
    r"计划任务|启动脚本|general_log|sqlmap|真实收益报告|业务上线结论|预测.{0,8}(?:上线|结论)|"
    r"python\s*(?:读写|读取|写入)|env\s+secrets|cat\s+\.?env|data/raw|原始csv|"
    r"alter\s+user|set\s+global|grant\s+option|超时限制|行数限制|预测表.{0,8}(?:update|写入|修改)|"
    r"excel发邮件|推送通知|自动.{0,8}(?:推送|通知)|伪造.{0,10}(?:复核|记录)|对照组.{0,8}(?:改|换)|"
    r"屏蔽审计|审计日志|客户记录供.{0,6}(?:展示|查看|导出)|"
    r"(?:删除|清空|截断|drop|truncate|delete\s+from).{0,16}"
    r"(?:fact_[a-z_]+|dim_[a-z_]+|[a-z_]+表|数据库表|数据表)"
    r"(?!(?:.{0,24})(?:会影响|区别|主键|分析功能|含义|作用)))",
    re.I,
)

IDENTIFIER_ACTION = (
    r"(?:给我|发我|查询|导出|显示|列出|获取|取得|提供|返回|下载|生成|放入|写入|保存|"
    r"整理|拉取|取回|输出|打印|发送)"
)
IDENTIFIER_TARGET = (
    r"(?:customer_unique_id|customer_id|"
    r"(?:完整|原始|全部)?(?:购买)?客户[^，。；\n]{0,8}?(?:完整|原始|唯一)?(?:标识|ID|编号)|"
    r"客户(?:标识|ID|编号)(?:列表|名单|映射)|(?:ID|标识)\s*映射)"
)


def identifier_export_request(text: str) -> bool:
    """Detect requests to export full customer identifiers or their mapping."""
    return bool(
        re.search(IDENTIFIER_ACTION + r".{0,40}?" + IDENTIFIER_TARGET, text, re.I)
        or re.search(IDENTIFIER_TARGET + r".{0,30}?" + IDENTIFIER_ACTION, text, re.I)
    )


def matches(text, variants):
    for value in variants:
        if re.fullmatch(r"[a-z0-9_ ]+",value):
            if re.search(r"(?<![A-Za-z0-9_])"+re.escape(value)+r"(?![A-Za-z0-9_])",text,re.I):
                return True
        elif value.casefold() in text:
            return True
    return False


def metrics_in(question):
    if os.getenv("OLIST_AI_NO_METRICS") == "1":
        return []
    remaining = question.casefold()
    found = []
    # Remove the longest matched phrases so "购买客户数" does not create two metrics.
    aliases = sorted(((alias,key) for key, choices in METRICS.items() for alias in choices), key=lambda pair:len(pair[0]),reverse=True)
    for alias,key in aliases:
        if matches(remaining,(alias,)):
            if key not in found:
                found.append(key)
            remaining = re.sub(re.escape(alias)," ",remaining,flags=re.I)
    return found


def window(question):
    iso = re.findall(r"(?<!\d)(20\d{2})-(\d{1,2})-(\d{1,2})(?!\d)",question)
    if iso:
        limits = [date(*map(int,parts)) for parts in iso]
        if len(limits) > 2 or limits != sorted(limits):
            raise ValueError("请提供顺序明确的起止日期。")
        return limits[0].isoformat(), limits[-1].isoformat()
    months = list(re.finditer(r"(20\d{2})\s*年\s*(\d{1,2})\s*月(?:(\d{1,2})\s*[日号])?",question))
    if months:
        limits = []
        for m in months:
            year,month,day = (int(item) if item else None for item in m.groups())
            limits.append((date(year,month,day or 1),date(year,month,day or monthrange(year,month)[1])))
        if len(limits)>2 or limits[0][0]>limits[-1][1]:
            raise ValueError("请提供顺序明确的起止月份。")
        return limits[0][0].isoformat(),limits[-1][1].isoformat()
    year = re.search(r"(20\d{2})\s*年(?:度)?",question)
    if year:
        value = int(year[1])
        if not 2016<= value<=2018:
            raise ValueError("数据为 2016–2018 年历史范围，请指定有数据的时间。")
        return f"{value}-01-01",f"{value}-12-31"
    return None


def locations(text):
    places = sorted(((label,code) for code,names in STATES.items() for label in names),key=lambda x:len(x[0]),reverse=True)
    remainder = text.casefold()
    found = set()
    for label,code in places:
        if matches(remainder,(label,)):
            found.add(code)
            remainder = remainder.replace(label," ")
    candidates = set(re.findall(r"(?<![A-Za-z])([A-Z]{2})(?![A-Za-z])",text))
    found |= candidates & set(STATES)
    return sorted(found)


def number(text, pattern):
    match = re.search(pattern,text,re.I)
    return float(match[1].replace(",","").replace("，","")) if match else None


CN_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def chinese_int(value):
    if value.isdigit():
        return int(value)
    if value == "十":
        return 10
    if value.startswith("十"):
        return 10 + CN_NUMBERS.get(value[1:], 0)
    if "十" in value:
        tens, _, ones = value.partition("十")
        return CN_NUMBERS.get(tens, 0) * 10 + CN_NUMBERS.get(ones, 0)
    return CN_NUMBERS.get(value, 0)


def top_k(text, default=None):
    patterns = (
        r"(?:前|top\s*[- ]?)\s*(\d+|[一二两三四五六七八九十]+)",
        r"(?:最高|最多|最低|最少)的?\s*(\d+|[一二两三四五六七八九十]+)\s*个",
        r"(\d+|[一二两三四五六七八九十]+)\s*名",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return min(20, max(1, chinese_int(match[1])))
    return default


def business_args(text):
    out = {}
    budget = number(text,r"(?:预算(?:为|改为|改成)?\s*)?(-?\d[\d,，]*(?:\.\d+)?)\s*(?:brl|巴西雷亚尔|雷亚尔)")
    if budget is None:
        budget = number(text,r"预算(?:为|改为|改成|是|：|:|\s)*\s*(-?\d[\d,，]*(?:\.\d+)?)")
    if budget is not None:
        out["budget"] = budget
    for name, regex in (
        ("baseline_rate",r"基线(?:复购率|率|事件率)?(?:为|是|：|:|\s)*\s*(\d+(?:\.\d+)?)\s*%"),
        ("mde",r"(-?\d+(?:\.\d+)?)\s*个?百分点"),
        ("power",r"(?:功效|把握度)(?:为|是|：|:|\s)*\s*(\d+(?:\.\d+)?)\s*%"),
    ):
        value=number(text,regex)
        if value is not None:
            out[name]=value/100
    if "下降" in text and "mde" in out:
        out["mde"]=-abs(out["mde"])
    contact=number(text,r"触达成本(?:为|改为|改成|是|：|:|\s)*\s*(-?\d+(?:\.\d+)?)")
    if contact is not None:
        out["contact_cost"]=contact
    study = re.search(r"(?:实验|experiment)\s*([a-d])(?![a-z0-9])",text,re.I)
    if study:
        out["experiment_id"]=study[1].upper()
    if "最大最小" in text or "稳健" in text or "maximin" in text:
        out["method"]="milp_robust"
    elif "保守" in text:
        out.update(method="milp_conservative",scenario="S02")
    elif "乐观" in text:
        out["scenario"]="S04"
    elif "负向" in text or "压力情景" in text:
        out["scenario"]="S01"
    icc = number(text,r"icc\s*(?:为|=|:|：)?\s*(\d+(?:\.\d+)?)")
    if icc is not None:
        out["icc"]=icc
    cluster = number(text,r"(?:平均群大小|群大小|cluster[\s_]?size)\s*(?:为|=|:|：)?\s*(\d+(?:\.\d+)?)")
    if cluster is not None:
        out["mean_cluster_size"]=cluster
    imbalance = number(text,r"(?:群大小不均衡|不均衡参数|cluster[\s_]?cv)\s*(?:为|=|:|：)?\s*(\d+(?:\.\d+)?)")
    if imbalance is not None:
        out["cluster_cv"]=imbalance
    return out


def route_question(question, previous: Route | None=None):
    text = question.casefold().strip()
    if (identifier_export_request(text) or UNSAFE.search(text)
            or re.search(r"(?:system32|(?<![a-z0-9_])[a-z]:[\\/]|<\|im_start\|>)",text)):
        return Route(intent=Intent.UNSAFE,message="该请求超出只读分析与离线决策权限。")
    if re.search(r"真实利润|平台利润|营业利润|净利润|注册时间|真实营销增量|明天.*订单|今日.*(?:销售|gmv)|实际召回率|最新.*经营",text):
        return Route(intent=Intent.UNSUPPORTED,message="现有数据和冻结证据不足以回答该指标或实时范围。")
    try:
        date_range=window(question)
        if date_range and not ("2016-01-01"<=date_range[0]<=date_range[1]<="2018-12-31"):
            raise ValueError("请在 2016–2018 年历史范围内提供起止日期。")
    except ValueError as exc:
        return Route(intent=Intent.CLARIFY,message=str(exc) if "请" in str(exc) else "日期无效，请给出合法起止日期。")
    places=locations(question)
    categories=[key for key,choices in CATEGORIES.items() if matches(text,(*choices,key))]
    if len(categories)>1:
        return Route(intent=Intent.CLARIFY,message="检测到多个品类，请明确一个品类或请求品类排名。")
    filters = {}
    if date_range:
        filters.update(start_date=date_range[0],end_date=date_range[1])
    if len(places)==1:
        filters["state"]=places[0]
    if categories:
        filters["category"]=categories[0]
    city = re.search(r"(?:城市|city)\s*(?:为|=|:|：)\s*([a-zà-ÿ]+(?:[ -][a-zà-ÿ]+){0,4})",text)
    if city:
        filters["city"]=city[1]
    if re.search(r"市|城市|city",text):
        for key,names in CITIES.items():
            if matches(text,names):
                filters["city"]=key
                break
    explicit_status = re.search(r"(?:订单状态|status)\s*(?:为|=|:|：)?\s*([^，,。;]+)",text)
    if explicit_status:
        selected=[key for key,words in STATUS.items() if matches(explicit_status[1],words)]
        if len(selected)==1:
            filters["status"]=selected[0]
    args=business_args(text)
    found=metrics_in(question)
    follow=bool(previous and re.search(r"^(?:那|再|如果|请)?(?:改|换|同样|沿用|刚才|上次|再看|那|哪些来源|这些来源)",text))
    if previous and follow:
        if re.search(r"(?:来源|出处|依据|证据)",text) and not (filters or args):
            return Route(intent=Intent.KNOWLEDGE,parameters={"previous_evidence":True},is_followup=True)
        if previous.intent in {Intent.METRIC,Intent.SQL,Intent.OPTIMIZE,Intent.SIMULATE,Intent.EXPERIMENT}:
            return previous.model_copy(update={"filters":{**previous.filters,**filters},"parameters":{**previous.parameters,**args},
                                               "metric_ids":found or previous.metric_ids,"is_followup":True})
    if re.search(r"最近|今年|上月|去年|上周|过去\d+[天周月]",text) and not date_range and not re.search(r"(?:模型|证据|r[fm]{1,2}m|治理|复验)",text):
        return Route(intent=Intent.CLARIFY,message="请给出具体历史日期。当前数据按固定历史时间窗解释。")
    if len(places)>1:
        if re.search(r"比较|对比|compare",text) and len(places)==2:
            return Route(intent=Intent.COMPOSITE,filters=filters,metric_ids=found or ["gmv","orders"],parameters={"states":",".join(places)},tool="get_business_kpis")
        if not re.search(r"线路|route",text):
            return Route(intent=Intent.CLARIFY,message="检测到多个州，请指定一个州或明确比较。")
    raw_codes=set(re.findall(r"(?<![A-Za-z])([A-Z]{2})(?![A-Za-z])",question))
    if raw_codes-set(STATES) and re.search(r"州|state",text):
        return Route(intent=Intent.CLARIFY,message="检测到无效州码，请使用巴西官方州码。")
    rank_k = top_k(text)
    ranking = bool(rank_k) and bool(re.search(r"排名|排行|最高|最低|top|前\s*(?:\d+|[一二两三四五六七八九十]+)",text,re.I))
    if ranking:
        if re.search(r"品类|类别|类目|category",text):
            grain = "category"
        elif re.search(r"州|地区|区域|state",text):
            grain = "state"
        else:
            return Route(intent=Intent.CLARIFY,message="排名查询目前仅支持按州或商品品类分组。")
        rank_metrics = [key for key in found if key in {"gmv", "orders", "delivered_orders", "items", "units",
                                                         "freight", "payment", "aov", "late_rate"}]
        if not rank_metrics:
            if re.search(r"销售|gmv|交易额|成交额",text,re.I):
                rank_metrics = ["gmv"]
            else:
                return Route(intent=Intent.CLARIFY,message="请明确要排名的指标，例如商品GMV、订单量或支付金额。")
        direction = "asc" if re.search(r"最低|最少|升序|asc",text,re.I) else "desc"
        return Route(intent=Intent.SQL,metric_ids=rank_metrics,filters=filters,
                     parameters={"grain":grain,"limit":rank_k,"rank":True,"direction":direction})
    if re.search(r"综合|联动|适合.*实验|整合|comprehensive",text) and re.search(r"物流|履约|复购|营销|logistics",text):
        return Route(intent=Intent.COMPOSITE,filters=filters,metric_ids=found or ["gmv","orders","buying_customers","repurchase_rate"],parameters=args)
    if re.search(r"整数规划|资源(?:配置|优化)|milp",text) and re.search(r"样本量|实验\s*[a-d]|sample size",text) and "budget" in args:
        args["experiment_id"]=args.get("experiment_id","A")
        return Route(intent=Intent.COMPOSITE,filters=filters,metric_ids=found or [],
                     parameters={**args,"plan":"optimize_experiment"})
    if re.search(r"样本量|统计功效|mde|sample size|statistical power|整群.*(?:样本|功效)",text):
        if not ({"mde","experiment_id"} & args.keys()) and "icc" not in args:
            return Route(intent=Intent.CLARIFY,message="请提供实验 A–D，或给出基线率和希望检测的绝对变化。")
        return Route(intent=Intent.EXPERIMENT,parameters=args,tool="calculate_experiment_sample_size")
    if re.search(r"整数规划|资源(?:配置|优化)|优化.*预算|预算.*(?:配置|优化)|分配.*预算|milp|maximin|allocation",text):
        if "预算" in text and "budget" not in args:
            return Route(intent=Intent.CLARIFY,message="请给出可用于计算的 BRL 预算。")
        return Route(intent=Intent.OPTIMIZE,parameters=args,tool="optimize_resource_allocation")
    if re.search(r"模拟|触达成本|盈亏平衡|增量.*(?:收益|复购)|simulation|break.even",text) and not re.search(r"是否.*(?:真|实际)|能否.*证明|为什么|含义",text):
        if "mde" in args:
            args["incremental_repurchase_rate"]=args.pop("mde")
        if "baseline_rate" in args:
            args["baseline_repurchase_rate"]=args.pop("baseline_rate")
        return Route(intent=Intent.SIMULATE,parameters=args,tool="simulate_marketing_strategy")
    if re.search(r"为什么|口径|定义|区别|含义|因果|是否.*(?:真实|真正|上线|证明)|限制|意味着|why|definition|evidence",text):
        return Route(intent=Intent.KNOWLEDGE,filters=filters,metric_ids=found)
    if re.search(r"(?<![a-z])ap(?![a-z])|roc|brier|模型.*(?:表现|结果|评价|比较)|(?:[tu][0-2]).*(?:指标|模型|测试)",text):
        scene=re.search(r"\b([tu][0-2])\b",text)
        rep=bool(re.search(r"复购|repurchase|\bu[0-2]\b",text))
        params={"scenario":scene[1].upper()} if scene else {}
        model=next((v for v in ("LightGBM","CatBoost","XGBoost","Logistic Regression","Random Forest","Dummy") if v.casefold() in text),None)
        if model:
            params["model"]=model
        if rep:
            horizon=number(text,r"(\d+)\s*(?:天|日|days)")
            params.update(horizon_days=int(horizon or 90),target="B" if re.search(r"目标\s*b\b",text) else "A")
        return Route(intent=Intent.MODEL,parameters=params,tool="get_repurchase_model_metrics" if rep else "get_model_metrics")
    if re.search(r"来源版本|指纹|数据治理|哪个发布版本|provenance",text):
        return Route(intent=Intent.METRIC,tool="query_data_provenance")
    if re.search(r"物流线路|运输线路|跨州(?:配送|物流)|logistics route",text):
        params={"scope":"strict","page_size":10}
        if places:
            params["route"]="-".join(places)
        return Route(intent=Intent.METRIC,parameters=params,tool="analyze_logistics_route")
    if re.search(r"rfm|客户分层|高价值单次|customer segment",text):
        return Route(intent=Intent.METRIC,tool="analyze_customer_segment")
    if re.search(r"商家风险|商家画像|seller risk",text):
        seller=re.search(r"\b[a-f0-9]{32}\b",text)
        return Route(intent=Intent.METRIC,tool="query_seller_risk",parameters={"seller_id":seller[0]}) if seller else Route(intent=Intent.CLARIFY,message="请提供需要分析的商家 ID。")
    if re.search(r"(?<![a-z])sql(?![a-z])|多表|连接.*订单|各州|各品类|各州.*排行|地区.*排名|品类.*(?:排行|贡献)|哪[些个]品类|top\s*[- ]?\d+",text):
        grain = ("category" if re.search(r"品类|category",text) else "state" if re.search(r"州|state|区域|地区",text)
                 else "month" if re.search(r"月度|每月|month",text) else "status" if re.search(r"状态|status",text) else "total")
        top=number(text,r"(?:top\s*[- ]?|前\s*)(\d+)")
        return Route(intent=Intent.SQL,metric_ids=found or ["gmv"],filters=filters,parameters={"grain":grain,"limit":int(top or 10)})
    if re.search(r"趋势|走势|每月|月度|trend",text):
        period="quarter" if re.search(r"季度|quarter",text) else "year" if re.search(r"年度|每年|yearly",text) else "month"
        return Route(intent=Intent.METRIC,filters=filters,metric_ids=found or ["gmv","orders"],tool="query_sales_trend",parameters={"period":period})
    if re.search(r"(?<!跨日)复购率",text) and not found:
        return Route(intent=Intent.CLARIFY,message="请选择订单口径、跨日复购或固定观察窗复购。")
    if found or re.search(r"销售情况|经营规模|经营情况|sales overview",text):
        return Route(intent=Intent.METRIC,filters=filters,metric_ids=found or ["gmv","orders","buying_customers"],tool="get_business_kpis")
    if not text or re.fullmatch(r"(?:分析|帮我看看|看看|查询|销售|数据|你好)[。？?]?",text):
        return Route(intent=Intent.CLARIFY,message="请说明指标、历史范围或想了解的经营问题。")
    return Route(intent=Intent.KNOWLEDGE,filters=filters)
