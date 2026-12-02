"""Shared components for the local Olist dashboard."""

from dataclasses import dataclass
from html import escape
import io
import json
import math
import os
from urllib.parse import urlsplit

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PALETTE = ["#006e70", "#3861a9", "#da7935", "#8475b9", "#3e8f9d", "#a44c68", "#737f97"]
INK = "#142840"
LABELS = {
    "gmv": "商品 GMV", "gmv_brl": "商品 GMV", "orders": "订单量", "customers": "去重客户数", "aov": "平均订单商品额",
    "items": "商品件数", "payment": "支付金额", "freight": "运费", "period": "期间", "state": "收货州", "customer_state": "收货州",
    "city": "城市", "customer_city": "城市", "category_id": "品类", "category_name_en": "品类", "seller_id": "商家 ID", "order_id": "订单 ID",
    "product_id": "商品 ID", "customer_unique_id": "稳定客户 ID", "status": "订单状态", "segment_label": "客户分层", "segment": "分层",
    "user_count": "客户数", "repeat_rate_pct": "复购率（%）", "late_rate_pct": "逾期率（%）", "late_rate": "逾期率",
    "review_score": "评价分数", "avg_review_score": "平均评价", "negative_rate": "负面评价率", "delivery_days": "平均配送天数",
    "scenario": "预测场景", "model": "模型", "ap": "AP", "roc_auc": "ROC-AUC", "brier": "Brier Score", "hhi": "HHI",
    "split": "数据划分", "scope": "统计口径", "analysis_scope": "统计口径", "expected_net_benefit": "假设净收益",
    "allocated_quantity": "分配单位数", "allocated_cost": "占用预算（BRL）", "budget": "预算（BRL）",
    "business_status": "业务状态", "data_nature": "证据性质", "experiment_id": "实验", "strategy_id": "策略", "scenario_id": "情景",
    "assignment_group": "分配组", "unit_id": "随机化单位 ID", "status_code": "状态", "n": "样本量", "events": "事件数",
    "total": "匹配记录", "validation_status": "验证状态", "purchase_date": "下单日期", "probability": "冻结概率",
}

CSS = """
<style>
:root { --bi-ink:#142840; --bi-muted:#526b82; --bi-navy:#10243d; --bi-teal:#087f7d; }
[data-testid="stAppViewContainer"] { background:#f5f8fb; }
[data-testid="stHeader"] { background:#f5f8fb; }
[data-testid="stMainBlockContainer"] { max-width:1650px; padding-top:2.4rem; padding-bottom:2rem; }
[data-testid="stElementContainer"]:has(.bi-page-ready) { display:none; }
[data-testid="stSidebar"] { background:linear-gradient(170deg,#0c2038,#132e47 72%,#10253f); }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] span, [data-testid="stSidebar"] label { color:#e3edf7; }
[data-testid="stSidebarNavItems"] { padding-bottom:.25rem; }
[data-testid="stSidebarNav"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSeparator"],
[data-testid="stSidebarNav"] [data-testid="stSidebarNavLink"] {color:#dcebf6;}
[data-testid="stNavSectionHeader"] {color:#a9c5d8 !important; opacity:1 !important;}
[data-testid="stSidebarNav"] ul > div,
[data-testid="stSidebarNav"] section > div:first-child {color:#a9c5d8;}
[data-testid="stAppDeployButton"] {display:none;}
[data-testid="stSidebarNavLink"] { border-radius:9px; margin:.1rem .3rem; padding:.27rem .58rem; }
[data-testid="stSidebarNavLink"]:hover { background:rgba(200,226,244,.1); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background:#214d64; border-left:3px solid #6cdec7; }
[data-testid="stSidebarNavSeparator"] { border-color:#365063; }
.bi-brand{ color:white; display:flex; align-items:center; gap:.75rem; padding:.7rem .25rem 1.15rem; }
.bi-mark { width:38px;height:38px;display:grid;place-items:center;background:#75dfc6;color:#10253e;border-radius:10px;font-weight:850;letter-spacing:-.12em;padding-right:3px; }
.bi-brand-title {font-weight:780;font-size:1.15rem;letter-spacing:.01em;color:#fff;line-height:1.25;}
.bi-brand-sub {color:#aac0d1;font-size:.73rem;}
.bi-primary-header { display:flex; flex-wrap:wrap; align-items:flex-start; justify-content:space-between; gap:1rem; border-radius:16px;
 padding:1.35rem 1.65rem; min-height:123px; background:linear-gradient(103deg,#112a46 0%,#183651 63%,#124550 100%); color:#f6fbfc; }
.bi-primary-header h1 { font-size:clamp(1.65rem,2.25vw,2.15rem); color:#fff; margin:.2rem 0 .34rem; padding:0; letter-spacing:.015em; line-height:1.18; }
.bi-primary-header p { color:#c8deeb; margin:.14rem 0 0; font-size:.9rem; }
.bi-scope { font-size:.73rem; font-weight:650; color:#a9e6d8; letter-spacing:.10em; }
.bi-header-meta { display:flex; flex-wrap:wrap; gap:.5rem; max-width:32rem; justify-content:flex-end; align-items:center; }
.bi-meta { padding:.31rem .58rem; color:#eff9fb; border:1px solid #7095a7; border-radius:6px; font-size:.76rem; line-height:1.38; }
.bi-kpis {display:grid; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:.72rem; margin:.36rem 0 1.1rem; }
.bi-kpi{background:#fff;border:1px solid #dce5ed;border-radius:12px; padding:.74rem .85rem .66rem; border-top:3px solid #87b9bf; min-width:0; }
.bi-kpi[data-risk="true"] {border-top-color:#d98f66;}
.bi-kpi-label {color:#4c667c;font-size:.82rem;line-height:1.24;}
.bi-kpi-number {color:var(--bi-ink);font-variant-numeric:tabular-nums;font-size:clamp(1.06rem,1.56vw,1.66rem);font-weight:770;margin:.38rem 0 .22rem;white-space:nowrap;}
.bi-kpi-sub {color:#586d80;font-size:.68rem;line-height:1.35;overflow-wrap:anywhere;}
.bi-insight {background:#e8f5f3;border-left:4px solid #238b82;border-radius:8px;color:#214e56;padding:.68rem .8rem;margin:.18rem 0 .8rem;font-size:.87rem;}
.bi-subtitle{font-size:1.04rem;font-weight:760;color:var(--bi-ink);margin:.1rem 0 .35rem;}
.bi-fixed {font-size:.8rem;color:#4e667a;margin:.1rem 0 .58rem;}
[data-testid="stRadio"] label,[data-testid="stSelectbox"] label,[data-testid="stNumberInput"] label {font-size:.83rem;}
[data-testid="stForm"] {background:#fff;border-color:#dae6ef;border-radius:12px;padding:.78rem .85rem;}
[data-testid="stExpander"] {background:#fff;border-radius:10px;}
[data-testid="stDataFrame"] {background:#fff;border-radius:10px;}
div[data-testid="stPlotlyChart"] {background:#fff;border:1px solid #e2eaf1;border-radius:12px;overflow:hidden;}
@media(max-width:900px){ .bi-primary-header {padding:1rem;}.bi-header-meta {justify-content:flex-start;}.bi-kpis{grid-template-columns:repeat(auto-fit,minmax(132px,1fr));} }
</style>
"""


@dataclass(frozen=True)
class Result:
    data: object
    meta: dict
    warnings: list


def api_url():
    url = os.environ.get("OLIST_BI_API_URL", "http://127.0.0.1:8000").rstrip("/")
    location = urlsplit(url)
    if location.scheme != "http" or location.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("API 地址须为本机 HTTP 服务。")
    if location.path or location.username or location.password or location.query or location.fragment:
        raise ValueError("API 地址须为不含路径或认证参数的本机地址。")
    return url


@st.cache_data(ttl=120, max_entries=256, show_spinner=False)
def _get(base, api_version, path, params):
    with httpx.Client(timeout=14.0, trust_env=False) as client:
        response = client.get(base + path, params=params)
    return extract(response)


def extract(response):
    data = response.json()
    if response.is_success and data.get("status", "success") not in {"error", "failed"}:
        return Result(data.get("data", data), data.get("metadata", {}), data.get("warnings", []))
    error_payload = data.get("error")
    detail = data.get("message") or data.get("detail") or error_payload
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail")
    if isinstance(detail, list):
        detail = "；".join(f"{' / '.join(str(x) for x in v.get('loc', []))} {v.get('msg', '')}" for v in detail)
    safe = str(detail)[:300] if isinstance(detail, str) else "请求未能完成。"
    if response.status_code >= 500:
        asset_code = error_payload.get("error_code") if isinstance(error_payload, dict) else None
        if asset_code in {"REQUIRED_ASSET_MISSING", "REQUIRED_ASSET_CORRUPTED", "REQUIRED_ASSET_UNREADABLE"}:
            safe = str(error_payload.get("message") or "所需冻结资产不可用。")[:300]
        else:
            safe = "后端查询暂不可用。请查看 API 或数据源状态。"
    raise ValueError(f"HTTP {response.status_code} · {safe}")


def request(path, params=None, *, payload=None, quiet=False):
    try:
        base = api_url()
        path = path if path.startswith("/") else "/api/v1/" + path
        if payload is None:
            key = () if params is None else tuple(sorted((k, v) for k, v in params.items() if v is not None and v != ""))
            # The status response supplies the version used by the data queries.
            scope = "" if path in {"/health", "/api/v1/system/status"} else st.session_state.get("_bi_cache_scope", "")
            return _get(base, scope, path, key)
        with httpx.Client(timeout=45.0, trust_env=False) as client:
            return extract(client.post(base + path, json=payload))
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        if not quiet:
            if isinstance(exc, httpx.TimeoutException):
                st.error("请求超时。可缩小筛选范围或减少计算规模后重试。")
            elif isinstance(exc, httpx.HTTPError):
                st.error("API 服务连接失败。请确认 FastAPI 已启动，并核对本机端口。")
            else:
                st.error(str(exc))
        return Result(None, {}, ["request_failed"])


def dataset(name, *, page=1, page_size=50, quiet=False, **params):
    return request(f"datasets/{name}", {"page": page, "page_size": page_size, **params}, quiet=quiet)


def dataframe(value):
    if isinstance(value, Result):
        value = value.data
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, dict):
        for key in ("rows", "records", "items", "results", "data"):
            if isinstance(value.get(key), list):
                return pd.DataFrame(value[key])
        return pd.DataFrame([value]) if value else pd.DataFrame()
    return pd.DataFrame(value or [])


def first_column(df, choices):
    if isinstance(choices, str):
        choices = (choices,)
    return next((c for c in choices if c in df), None)


def number(value, kind="float"):
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    try:
        value = float(value)
    except (ValueError, TypeError):
        return str(value)
    if not math.isfinite(value):
        return "—"
    if kind == "int":
        return f"{value:,.0f}"
    if kind == "money":
        return f"R$ {value:,.2f}"
    if kind == "compact_money":
        return f"R$ {value/1_000_000:,.2f} M" if abs(value) >= 1_000_000 else f"R$ {value:,.2f}"
    if kind == "rate":
        return f"{100*value:.2f}%"
    if kind == "percent":
        return f"{value:.2f}%"
    if kind == "pp":
        return f"{100*value:+.3f} pp"
    return f"{value:,.4g}" if abs(value) < 1 else f"{value:,.2f}"


def _escaped(value):
    return escape(str(value), quote=True)


def sidebar_brand():
    with st.sidebar:
        st.markdown('<div class="bi-brand"><span class="bi-mark">O.</span><div><div class="bi-brand-title">Olist Analytics</div><div class="bi-brand-sub">电商经营决策平台</div></div></div>', unsafe_allow_html=True)


def header(title, description, section, status):
    status = status if isinstance(status, dict) else {}
    mode = status.get("data_source_mode") or status.get("data_source") or status.get("mode") or "连接未确认"
    if isinstance(mode, dict):
        mode = mode.get("mode", "连接未确认")
    state = "冻结历史数据演示模式" if mode == "FROZEN_DEMO" else "MySQL 只读模式" if mode == "MYSQL" else str(mode)
    public_demo = status.get("public_demo") is True
    if public_demo:
        state = "合成公开演示模式"
    cutoff = status.get("data_cutoff") or status.get("observation_end") or status.get("data_end") or "2018-07-31"
    version = status.get("release_version") or status.get("source_version") or status.get("phase12_release_version")
    items = [state, f"历史参考日 {cutoff}"]
    if public_demo:
        items.insert(0, "SYNTHETIC_DEMO")
    if mode == "MYSQL" and isinstance(status.get("database"), dict):
        items.append("MySQL 已连接" if status["database"].get("connected") else "MySQL 未连接")
    if isinstance(version, str) and version:
        items.append(version)
    st.markdown(
        f'<div class="bi-primary-header"><div><div class="bi-scope">Olist Analytics · {_escaped(section)}</div><h1>{_escaped(title)}</h1>'
        f'<p>{_escaped(description)}</p></div><div class="bi-header-meta">'
        + "".join(f'<span class="bi-meta">{_escaped(item)}</span>' for item in items)
        + "</div></div>", unsafe_allow_html=True)
    if public_demo:
        st.warning("当前为合成公开演示数据，不代表真实 Olist 历史经营结果。")


def subtitle(text):
    st.markdown(f'<div class="bi-subtitle">{_escaped(text)}</div>', unsafe_allow_html=True)


def fixed(text):
    st.markdown(f'<div class="bi-fixed">{_escaped(text)}</div>', unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="bi-insight">{_escaped(text)}</div>', unsafe_allow_html=True)


def cards(values, definitions, *, context="历史参考窗", source="指标服务"):
    cards_html = []
    for key, title, kind, meaning in definitions:
        value = values.get(key)
        risk = str(key.startswith(("late", "negative", "cancellation"))).lower()
        cards_html.append(f'<div class="bi-kpi" data-risk="{risk}" title="{_escaped(meaning)} · {_escaped(source)}">'
                          f'<div class="bi-kpi-label">{_escaped(title)}</div><div class="bi-kpi-number">{_escaped(number(value, kind))}</div>'
                          f'<div class="bi-kpi-sub">{_escaped(context)}</div></div>')
    st.markdown('<div class="bi-kpis">' + "".join(cards_html) + "</div>", unsafe_allow_html=True)


def chart(result, title, x, y, *, mode="bar", color=None, top=16, x_label=None, y_label=None, key=None, hover=None,
          percent_y=False, interactive=False):
    frame = dataframe(result)
    x_col, y_col = first_column(frame, x), first_column(frame, y)
    color_col = first_column(frame, color) if color else None
    subtitle(title)
    if frame.empty or not x_col or not y_col:
        st.info("当前筛选无可绘制数据。")
        return None
    frame = frame.assign(**{y_col: pd.to_numeric(frame[y_col], errors="coerce")}).dropna(subset=[x_col, y_col])
    if frame.empty:
        st.info("当前指标没有有效值。")
        return None
    frame = frame.copy()
    if mode == "bar":
        frame = frame.sort_values(y_col, ascending=False, kind="stable").head(top)
    elif mode == "line":
        frame = frame.sort_values(x_col, kind="stable")
    hover_values = [c for c in hover or [] if c in frame]
    kwargs = dict(data_frame=frame, x=x_col, y=y_col, color=color_col, color_discrete_sequence=PALETTE,
                  labels={x_col: x_label or LABELS.get(x_col, x_col), y_col:y_label or LABELS.get(y_col, y_col), **({color_col: LABELS.get(color_col, color_col)} if color_col else {})},
                  hover_data=hover_values, template="plotly_white")
    if mode == "line":
        fig = px.line(**kwargs, markers=len(frame) <= 90)
        fig.update_traces(line_width=2.6)
    elif mode == "scatter":
        fig = px.scatter(**kwargs, opacity=.75)
        fig.update_traces(marker_size=9)
    else:
        fig = px.bar(**kwargs, opacity=.94)
        fig.update_traces(marker_line_width=0)
        if x_col in {"seller_id", "order_id", "product_id", "customer_unique_id", "entity_id"}:
            ticks = frame[x_col].astype(str).drop_duplicates().tolist()
            fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=[v[:7]+"…" if len(v)>12 else v for v in ticks])
    fig.update_layout(height=330, margin=dict(l=48, r=22, t=18, b=55), font=dict(family="Arial, Microsoft YaHei, sans-serif", color=INK, size=12),
                      legend=dict(orientation="h", y=-.23, title=None), plot_bgcolor="#fff", paper_bgcolor="#fff", hoverlabel=dict(namelength=-1))
    fig.update_yaxes(gridcolor="#ebf0f5", zerolinecolor="#cbd7e3", tickformat=".1%" if percent_y else None)
    output = st.plotly_chart(fig, config={"displaylogo": False, "modeBarButtonsToRemove":["lasso2d", "select2d"]}, use_container_width=True,
                             key=key, on_select="rerun" if interactive else "ignore")
    return output


def heatmap(result, title, index, columns, value, *, key=None):
    df = dataframe(result)
    subtitle(title)
    if len(df) == 0 or not {index, columns, value} <= set(df):
        st.info("当前筛选无可绘制数据。")
        return
    matrix = df.pivot_table(index=index, columns=columns, values=value, aggfunc="first", observed=True)
    fig = go.Figure(go.Heatmap(z=matrix.values, x=list(matrix.columns), y=list(matrix.index), colorscale="Tealgrn", colorbar=dict(title=LABELS.get(value, value)), hoverongaps=False))
    fig.update_layout(template="plotly_white", height=390, margin=dict(l=80,r=26,t=15,b=44), xaxis_title=LABELS.get(columns, columns), yaxis_title=LABELS.get(index,index))
    st.plotly_chart(fig, key=key, use_container_width=True, config={"displaylogo":False})


def csv_bytes(frame):
    text = frame.copy()
    def neutralize(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
            return "'" + value
        return value
    for col in text.select_dtypes(include=["object", "string"]):
        text[col] = text[col].map(neutralize)
    out = io.BytesIO()
    text.to_csv(out, index=False, lineterminator="\n", encoding="utf-8-sig")
    return out.getvalue()


def download(frame, key, label="下载本页 CSV"):
    if not frame.empty:
        st.download_button(label, csv_bytes(frame), file_name=f"olist_{key}.csv", mime="text/csv", key=f"csv_{key}", on_click="ignore")


def table(result, title=None, *, columns=None, key, export=True, limit=100):
    frame = dataframe(result)
    if title:
        subtitle(title)
    if frame.empty:
        st.info("当前筛选没有匹配记录。")
        return frame
    if columns:
        matched = [v for v in columns if v in frame]
        if matched:
            frame = frame[matched]
    frame = frame.head(limit)
    cfg = {c: st.column_config.NumberColumn(LABELS.get(c,c), format="%.4f") for c in frame if c in {"ap","roc_auc","brier","late_rate","probability","negative_rate","roi"}}
    cfg.update({c: st.column_config.Column(LABELS.get(c,c)) for c in frame if c not in cfg})
    st.dataframe(frame, column_config=cfg, hide_index=True, use_container_width=True, height=min(435, 46 + 34 * len(frame)), key=f"table_{key}")
    if export:
        download(frame, key)
    return frame


def paged(loader, title, *, key, columns=None, page_size=25, export=True, meta=True):
    slot = f"page_{key}"
    page = int(st.session_state.get(slot, 1))
    result = loader(page, page_size)
    frame = dataframe(result)
    count_value = result.meta.get("total", result.meta.get("total_rows", result.meta.get("row_count_total")))
    if count_value is None:
        count_value = (page - 1) * page_size + len(frame) + (1 if len(frame) == page_size else 0)
    total = int(count_value)
    all_pages = max(1, (total + page_size - 1)//page_size)
    pages = min(int(result.meta.get("page_limit", all_pages)), all_pages)
    if page > pages:
        st.session_state[slot] = pages
        st.rerun()
    table(result, title, columns=columns, key=key, export=export)
    previous, info, next_page = st.columns([1,2,1], vertical_alignment="center")
    with previous:
        if st.button("上一页", key=f"prev_{key}", disabled=page <= 1, use_container_width=True):
            st.session_state[slot]=page-1
            st.rerun()
    with info:
        limit = " · 可缩小筛选查看其他记录" if pages < all_pages else ""
        st.caption(f"第 {page} / {pages} 页 · 匹配 {total:,} 条 · 每页 {page_size} 条{limit}")
    with next_page:
        if st.button("下一页", key=f"next_{key}", disabled=page >= pages, use_container_width=True):
            st.session_state[slot]=page+1
            st.rerun()
    if meta:
        evidence(result, key=key)
    return result


def evidence(*results, key=None, note=None):
    with st.expander("数据来源与指标口径", expanded=False):
        if note:
            st.markdown(note)
        for result in results:
            meta = result.meta
            if not meta:
                continue
            source = meta.get("source_version", "")
            nature = meta.get("data_nature", "")
            mode = meta.get("data_source", "")
            definition = meta.get("metric_definition", "")
            metadata = " · ".join(str(v) for v in [mode, nature, source, meta.get("business_status", "")] if v)
            if metadata:
                st.caption(metadata)
            if definition:
                st.write(definition)
            for msg in result.warnings:
                st.caption(str(msg))


def exports(value, key):
    st.download_button("导出本次 JSON", json.dumps(value, ensure_ascii=False, indent=2), f"olist_{key}.json",
                       "application/json", key=f"json_{key}", on_click="ignore")
    metrics = value.get("metrics", value) if isinstance(value, dict) else value
    if isinstance(metrics, dict):
        records = [{"metric": k, "value": v if not isinstance(v, (dict,list)) else json.dumps(v, ensure_ascii=False)} for k,v in metrics.items()]
        download(pd.DataFrame(records), key, label="导出本次 CSV")


def selected_option(label, values, *, key, include_all=True):
    options = ([""] if include_all else []) + list(dict.fromkeys(values or []))
    if not options:
        return None
    return st.selectbox(label, options, format_func=lambda x: "全部" if x == "" else str(x), key=key) or None


def query_context(date_start, date_end):
    return f"{date_start} 至 {date_end}" if date_start or date_end else "历史参考窗"
