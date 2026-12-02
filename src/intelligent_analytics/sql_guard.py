"""Compile reviewed Olist aggregate requests and check their full MySQL AST."""

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
import re
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError
from sqlglot.optimizer.scope import Scope, traverse_scope


TABLE_COLUMNS = {
    "fact_orders": frozenset(("order_id","customer_state","purchase_date","order_year_month","purchase_year",
                               "order_status","item_amount","item_count","freight_amount","payment_amount","is_late_delivery")),
    "fact_order_items": frozenset(("order_id","category_id","purchase_date","order_year_month","order_status","price","freight_value")),
}
STATES = frozenset("AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO".split())
START = date(2016, 9, 1)
MAIN_END = date(2018, 7, 31)
LAST = date(2018, 10, 31)
MAX_ROWS = 100
MAX_AST_NODES = 420
POLICY_VERSION = "olist-ai-sql-v1"
METRIC = Literal["gmv","orders","delivered_orders","items","units","freight","payment","aov","late_rate","completion_rate"]
DIMENSION = Literal["state","month","quarter","year","status","category"]
STATUS = Literal["delivered","shipped","unavailable","invoiced","processing","created","approved","canceled"]


class QuerySpec(BaseModel):
    model_config = ConfigDict(extra="forbid",frozen=True)
    metrics: Annotated[tuple[METRIC,...],Field(min_length=1,max_length=5)]
    dimensions: Annotated[tuple[DIMENSION,...],Field(max_length=3)] = ()
    start_date: date = START
    end_date: date = MAIN_END
    state: Annotated[str | None,Field(pattern=r"^[A-Z]{2}$")] = None
    category: Annotated[str | None,Field(pattern=r"^[a-z0-9_]{1,95}$")] = None
    status: STATUS | None = None
    sort_by: str | None = None
    descending: bool = True
    limit: Annotated[int,Field(ge=1,le=MAX_ROWS,strict=True)] = 20

    @model_validator(mode="after")
    def known_scope(self):
        if not START <= self.start_date <= self.end_date <= LAST:
            raise ValueError("日期应位于 2016-09-01 至 2018-10-31")
        if self.state and self.state not in STATES:
            raise ValueError("收货州应使用巴西官方州码")
        if len(set(self.metrics)) != len(self.metrics) or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("指标和分组维度必须唯一")
        if self.sort_by and self.sort_by not in self.metrics + self.dimensions:
            raise ValueError("排序字段必须是已请求指标或维度")
        if (self.category or "category" in self.dimensions) and set(self.metrics) & {"payment","late_rate"}:
            raise ValueError("品类商品行与订单付款、逾期率属于不同粒度")
        return self


class SQLPolicyError(ValueError):
    def __init__(self,code,message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Validation:
    valid: bool
    code: str
    message: str
    tables: tuple[str,...] = ()

    def as_dict(self):
        return {"valid":self.valid,"code":self.code,"message":self.message,"tables":list(self.tables),
                "policy_version":POLICY_VERSION,"allows_execution":False}


@dataclass(frozen=True)
class CompiledQuery:
    spec: QuerySpec
    sql: str
    parameters: tuple[str,...]
    columns: tuple[str,...]
    tables: tuple[str,...]
    digest: str

    def public(self):
        return {"sql":self.sql,"parameters":list(self.parameters),"tables":list(self.tables),"metric_ids":list(self.spec.metrics),
                "expected_columns":list(self.columns),"expected_grain":list(self.spec.dimensions) or ["aggregate"],
                "query_digest":self.digest,"policy_version":POLICY_VERSION,"filters":self.spec.model_dump(mode="json")}


# No anonymous, stored, file, locking or system functions are accepted.
NODES = frozenset("""select alias identifier literal limit from table tablealias where group order ordered column
    between placeholder and eq sum avg count distinct case if nullif coalesce div is not null star
    extract var year quarter concat join with cte paren tsordstodate cast datatype datatypeparam""".split())
DIM_FIELDS = {"state":"customer_state","month":"order_year_month","year":"purchase_year","status":"order_status","category":"category_id"}
PROJECTABLE = frozenset(DIM_FIELDS.values()) | {"purchase_date"}
INPUT_ALIASES = frozenset(("state","month","quarter","year","status","category"))


def _deny(code,message):
    raise SQLPolicyError(code,message)


def _source_columns(source):
    if isinstance(source,exp.Table):
        return TABLE_COLUMNS[source.name.lower()]
    if isinstance(source,Scope):
        return frozenset(item.alias_or_name.lower() for item in source.expression.expressions)
    _deny("UNSUPPORTED_SOURCE","查询来源必须是经过审核的正式表或聚合 CTE")


def _check_identifiers(scope):
    sources = {name.lower():_source_columns(source) for name,source in scope.sources.items()}
    selected = {item.alias.lower() for item in scope.expression.expressions if item.alias}
    for column in scope.columns:
        name,table = column.name.lower(),column.table.lower()
        if table:
            if table not in sources or name not in sources[table]:
                _deny("COLUMN_NOT_ALLOWED","字段不在当前来源的授权目录")
        elif name not in selected and sum(name in cols for cols in sources.values()) != 1:
            _deny("COLUMN_NOT_ALLOWED","字段不存在、未授权或引用存在歧义")
        if name == "order_id":
            count = column.find_ancestor(exp.Count)
            if not column.find_ancestor(exp.Join) and not (count and isinstance(count.this,exp.Distinct)):
                _deny("IDENTIFIER_EXPOSURE","订单标识只允许用作合法连接键或去重汇总")


def _check_grain(scope):
    physical = [src for src in scope.sources.values() if isinstance(src,exp.Table)]
    if not physical:
        return
    select = scope.expression
    group_items = (select.args.get("group") or exp.Group()).expressions
    groups = {group.sql(dialect="mysql",normalize=True) for group in group_items}
    group_aliases = {group.name.lower() for group in group_items if isinstance(group,exp.Column) and not group.table}
    if not any(expr.find(exp.AggFunc) for expr in select.expressions):
        _deny("AGGREGATE_REQUIRED","物理事实表必须按已登记粒度汇总")
    for projection in select.expressions:
        expression = projection.this if isinstance(projection,exp.Alias) else projection
        if expression.find(exp.AggFunc):
            continue
        if not expression.find(exp.Column) or projection.alias.lower() not in INPUT_ALIASES or not (
            projection.alias.lower() in group_aliases or expression.sql(dialect="mysql",normalize=True) in groups
        ) or any(c.name.lower() not in PROJECTABLE for c in expression.find_all(exp.Column)):
            _deny("DIMENSION_NOT_ALLOWED","只能显示已登记的分组维度和聚合指标")
    boundary = select.args.get("where")
    spans = [span for span in boundary.find_all(exp.Between)
             if isinstance(span.this,exp.Column) and span.this.name.lower()=="purchase_date"] if boundary else []
    if len(spans)!=1:
        _deny("DATE_RANGE_REQUIRED","必须提供购买日期范围")
    start,end = (spans[0].args[key] for key in ("low","high"))
    if isinstance(start,exp.Placeholder) and isinstance(end,exp.Placeholder):
        return
    if (isinstance(start,exp.Literal) and start.is_string and isinstance(end,exp.Literal) and end.is_string):
        try:
            if START<=date.fromisoformat(start.this)<=date.fromisoformat(end.this)<=LAST:
                return
        except ValueError:
            pass
    _deny("DATE_SCOPE_NOT_ALLOWED","购买日期边界必须在项目允许范围内")


def _check_join(tree):
    joins = list(tree.find_all(exp.Join))
    if len(joins)>1:
        _deny("TOO_MANY_JOINS","最多允许一次粒度已核验的连接")
    if not joins:
        return
    join = joins[0]
    outer = join.parent.args.get("from_")
    left = outer.this if outer else None
    right = join.this
    compare = join.args.get("on")
    if not (isinstance(left,exp.Table) and left.name.lower()=="fact_order_items"
            and isinstance(right,exp.Table) and right.name.lower()=="fact_orders"
            and not any(join.args.get(option) for option in ("side","method","using"))
            and join.kind in {"","INNER"} and isinstance(compare,exp.EQ)
            and all(isinstance(col,exp.Column) for col in (compare.this,compare.expression))
            and {col.sql(dialect="mysql",normalize=True) for col in (compare.this,compare.expression)}
            == {f"{left.alias_or_name.lower()}.order_id",f"{right.alias_or_name.lower()}.order_id"}):
        _deny("JOIN_NOT_ALLOWED","仅允许商品行到唯一订单的订单键连接")
    if any(c.table.lower()==right.alias_or_name.lower() and c.name.lower() in {"item_amount","freight_amount","payment_amount","item_count","is_late_delivery"}
           for c in tree.find_all(exp.Column)):
        _deny("GRAIN_MISMATCH","连接商品行时须避免重复汇总订单金额和订单履约指标")


def _read_ast(sql):
    if not isinstance(sql,str) or not (1 <= len(sql) <= 9000):
        _deny("SQL_LENGTH","SQL 长度超出限制")
    if any(ord(c)<32 and c not in "\t\r\n" for c in sql) or re.search(r"/\*|\*/|--|#",sql):
        _deny("SQL_COMMENTS","不接受注释、提示或控制字符")
    try:
        parsed = sqlglot.parse(sql,read="mysql")
    except (ParseError,TokenError,RecursionError):
        _deny("SQL_PARSE","无法按 MySQL 语法解析")
    if len(parsed)!=1 or not isinstance(parsed[0],exp.Select):
        _deny("READ_ONLY_STRUCTURE","只接受一条 SELECT 或带有聚合 CTE 的 SELECT")
    tree = parsed[0]
    nodes = list(tree.walk())
    if len(nodes)>MAX_AST_NODES or sum(1 for x in nodes if isinstance(x,exp.Select))>2:
        _deny("QUERY_COMPLEXITY","查询复杂度超出允许范围")
    if any(n.key not in NODES or n.comments for n in nodes):
        _deny("UNSUPPORTED_AST","SQL 含有未列入白名单的结构、函数或修饰符")
    if any(isinstance(n,exp.Star) and not isinstance(n.parent,exp.Count) for n in nodes):
        _deny("STAR_NOT_ALLOWED","禁止返回完整字段")
    if any(isinstance(n,exp.Extract) and (not isinstance(n.this,exp.Var) or n.this.name.upper() not in {"YEAR","YEAR_MONTH","QUARTER"})
           for n in nodes):
        _deny("PART_NOT_ALLOWED","时间分组粒度未获批准")
    physical = []
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    if len(cte_names)>1 or cte_names & TABLE_COLUMNS.keys() or (tree.args.get("with_") and tree.args["with_"].args.get("recursive")):
        _deny("CTE_NOT_ALLOWED","仅允许一个非递归聚合 CTE")
    for table in tree.find_all(exp.Table):
        if (table.db or table.catalog) or not isinstance(table.this,exp.Identifier):
            _deny("DATABASE_SCOPE","禁止跨数据库或表达式表")
        if table.name.lower() in TABLE_COLUMNS:
            physical.append(table.name.lower())
        elif table.name.lower() not in cte_names:
            _deny("TABLE_NOT_ALLOWED","数据表不在正式 AI 授权白名单")
    if not physical or len(physical)>2:
        _deny("TABLE_SCOPE","必须使用已登记的事实表")
    limit = tree.args.get("limit")
    if not (limit and isinstance(limit.expression,exp.Literal) and limit.expression.is_int
            and 1 <= int(limit.expression.this) <= MAX_ROWS+1):
        _deny("QUERY_LIMIT","必须使用有效的有界常数 LIMIT")
    _check_join(tree)
    for scope in traverse_scope(tree):
        _check_identifiers(scope)
        _check_grain(scope)
    return tuple(sorted(set(physical)))


def validate_sql(sql):
    """Report candidate syntax and safety without issuing an execution credential."""
    try:
        return Validation(True,"SAFE_STRUCTURE","通过 SQL 结构校验，执行须由受控查询计划签发",_read_ast(sql))
    except SQLPolicyError as error:
        return Validation(False,error.code,str(error))


def compile_query(spec):
    if not isinstance(spec,QuerySpec):
        spec = QuerySpec.model_validate(spec)
    line = bool(spec.category or "category" in spec.dimensions)
    joined = line and (spec.state is not None or "state" in spec.dimensions)
    base = "i" if line else "o"
    from_clause = "fact_order_items AS i" if line else "fact_orders AS o"
    if joined:
        from_clause += " INNER JOIN fact_orders AS o ON i.order_id = o.order_id"
    delivered = f"{base}.order_status = 'delivered'"
    amount = "i.price" if line else "o.item_amount"
    gmv = f"SUM(CASE WHEN {delivered} THEN {amount} END)"
    count = "COUNT(DISTINCT i.order_id)" if line else "COUNT(*)"
    lowered = "DISTINCT " if line else ""
    delivered_orders = f"COUNT({lowered}CASE WHEN {delivered} THEN {base}.order_id END)" if line else f"COUNT(CASE WHEN {delivered} THEN 1 END)"
    units = f"COUNT(CASE WHEN {delivered} THEN 1 END)" if line else f"COALESCE(SUM(CASE WHEN {delivered} THEN o.item_count END),0)"
    fields = {
        "gmv":gmv,"orders":count,"delivered_orders":delivered_orders,"items":units,"units":units,
        "freight":f"SUM(CASE WHEN {delivered} THEN {'i.freight_value' if line else 'o.freight_amount'} END)",
        "payment":"SUM(o.payment_amount)","late_rate":f"AVG(CASE WHEN {delivered} THEN CAST(o.is_late_delivery AS DECIMAL(18,12)) END)",
        "completion_rate":f"CAST({delivered_orders} AS DECIMAL(18,12)) / NULLIF({count},0)",
        "aov":f"{gmv} / NULLIF(COUNT(DISTINCT CASE WHEN {delivered} AND i.price IS NOT NULL THEN i.order_id END),0)"
              if line else f"AVG(CASE WHEN {delivered} THEN o.item_amount END)",
    }
    dimensions = {
        "state":"o.customer_state","month":f"{base}.order_year_month",
        "year":"YEAR(i.purchase_date)" if line else "o.purchase_year",
        "quarter":f"CONCAT(YEAR({base}.purchase_date), '-Q', QUARTER({base}.purchase_date))",
        "status":f"{base}.order_status","category":"i.category_id",
    }
    projections = [f"{dimensions[key]} AS `{key}`" for key in spec.dimensions]
    projections += [f"{fields[key]} AS `{key}`" for key in spec.metrics]
    predicates,params = [f"{base}.purchase_date BETWEEN ? AND ?"],[spec.start_date.isoformat(),spec.end_date.isoformat()]
    for value,column in ((spec.state,"o.customer_state"),(spec.category,"i.category_id"),(spec.status,f"{base}.order_status")):
        if value is not None:
            predicates.append(f"{column} = ?")
            params.append(value)
    query = f"SELECT {', '.join(projections)} FROM {from_clause} WHERE {' AND '.join(predicates)}"
    if spec.dimensions:
        query += " GROUP BY " + ", ".join(f"`{key}`" for key in spec.dimensions)
    columns = spec.dimensions + spec.metrics
    # The bounded aggregate CTE establishes an explicit output grain.
    query = f"WITH ai_rollup AS ({query}) SELECT {', '.join(f'`{key}`' for key in columns)} FROM ai_rollup"
    if spec.dimensions:
        order = list(spec.dimensions)
        if spec.sort_by:
            order = [spec.sort_by] + [key for key in order if key != spec.sort_by]
        query += " ORDER BY " + ", ".join(f"`{key}` {'DESC' if key==spec.sort_by and spec.descending else 'ASC'}" for key in order)
    query += f" LIMIT {spec.limit + 1}"
    tables = _read_ast(query)
    digest = sha256(json.dumps([POLICY_VERSION,query,params],separators=(",",":")).encode()).hexdigest()
    return CompiledQuery(spec,query,tuple(params),columns,tables,digest)


class PlanStore:
    """Bound, process-local, one-use validation state scoped to a conversation."""

    def __init__(self,ttl_seconds=180,max_items=128):
        self.ttl = ttl_seconds
        self.max_items = max_items
        self.items = {}
        self.lock = Lock()

    def issue(self,spec,session_id):
        query = compile_query(spec)
        now = monotonic()
        with self.lock:
            self.items = {key:entry for key,entry in self.items.items() if entry[0]>now}
            if len(self.items)>=self.max_items:
                _deny("PLAN_CAPACITY","等待中的查询已达到上限")
            key = token_urlsafe(24)
            self.items[key] = (now+self.ttl,session_id,query)
        return {**query.public(),"plan_id":key,"expires_in_seconds":self.ttl}

    def consume(self,plan_id,session_id):
        with self.lock:
            entry = self.items.get(plan_id)
            if not entry or entry[0]<=monotonic() or entry[1]!=session_id:
                _deny("INVALID_PLAN","查询计划不存在、已过期或不属于当前会话")
            self.items.pop(plan_id)
        return entry[2]
