"""Render phase-seven supply-side charts from the validated CSV exports."""

from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

style = import_module("05_user_analysis_charts")
common = import_module("06_retention_charts")
plt = style.plt

from matplotlib import colors
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter


MAIN = "截至 2018-07-31 下单且最终送达 · 商品 GMV 不含运费"
STRICT = "严格时间截断 · 下单和确认送达均不晚于 2018-07-31"
SOURCE = "数据来源：Olist / ecommerce_analysis · 金额单位 BRL · 商家以 seller_id 识别"
NO_DATA = common.NO_DATA
PURPLE = "#7659A8"
RED = "#A63F4B"
PALETTE = (style.BLUE, style.TEAL, style.AMBER, PURPLE, "#7A8BA5", "#996550")

FIGURE_NAMES = (
    "01_商家GMV分布图.png",
    "02_TOP20商家GMV排名.png",
    "03_商家GMV帕累托图.png",
    "04_商家GMV的Lorenz曲线.png",
    "05_月度GMV及活跃商家变化.png",
    "06_商家GMV增长贡献瀑布图.png",
    "07_商家同期群活跃率热力图.png",
    "08_商家规模与成长性矩阵.png",
    "09_品类GMV与竞争集中度矩阵.png",
    "10_商家服务质量分析图.png",
    "11_原始与平滑服务质量比例对比.png",
    "12_商家分层及GMV贡献图.png",
    "13_TOPSIS得分及评价方法比较图.png",
    "14_商家州际交易流向图.png",
)


def _number(value):
    return np.nan if value in ("", None) else float(value)


def _valid(row, *fields):
    return all(np.isfinite(_number(row[field])) for field in fields)


def _enabled(value):
    return str(value).strip().lower() in {"1", "1.0", "true", "yes"}


def _scope(rows, strict=False, single=False):
    labels = {"strict", "confirmed_20180731"} if strict else {"main", "main_20180731", "historical"}
    return [row for row in rows if (row.get("scope") or row.get("snapshot_id") or "main") in labels
            and (not single or row.get("order_scope") == "single_seller")]


def _footer(fig, detail):
    common._note(fig, detail, source=SOURCE)


def _axis_number(axis, side="y"):
    (axis.yaxis if side == "y" else axis.xaxis).set_major_formatter(FuncFormatter(style._format_number))


def _axis_percent(axis, side="y", decimals=0):
    (axis.yaxis if side == "y" else axis.xaxis).set_major_formatter(
        PercentFormatter(xmax=100, decimals=decimals)
    )


def _distribution(rows, path):
    rows = _scope(rows)
    amounts = np.array([float(row["gmv_brl"]) for row in rows if int(row["orders"]) > 0 and row["gmv_brl"]])
    positives = amounts[amounts > 0]
    median = np.median(amounts)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.1))
    fig.subplots_adjust(left=0.095, right=0.965, top=0.77, bottom=0.22, wspace=0.29)
    style._header(fig, "有效成交商家的商品 GMV 分布", f"{MAIN} · {len(amounts):,} 家")
    low, high = positives.min(), positives.max()
    if low == high:
        low, high = low / 1.2, high * 1.2
    for axis, values, bins, is_log, color in (
        (axes[0], amounts, 42, False, style.BLUE),
        (axes[1], positives, np.geomspace(low, high, 41), True, style.TEAL),
    ):
        style._style_axes(axis)
        axis.hist(values, bins=bins, color=color, edgecolor="white", linewidth=.5)
        if is_log:
            axis.set_xscale("log")
        axis.axvline(median, color=style.AMBER, linestyle="--", linewidth=1.4,
                     label=f"中位数 {median:,.2f} BRL")
        axis.legend(loc="upper right", frameon=False)
        axis.set_title("对数金额轴" if is_log else "原始金额轴", loc="left", fontweight="bold")
        axis.set(xlabel="商家商品 GMV（BRL）", ylabel="商家数（家）")
        _axis_number(axis, "x")
        _axis_number(axis)
    zero = int(np.sum(amounts == 0))
    _footer(fig, f"以有有效订单的商家为分母。零 GMV 商家 {zero:,} 家，只在原始金额图显示；右图分箱随金额等比增加。")
    style._save(fig, path)


def _top_sellers(rows, path):
    rows = sorted(_scope(rows), key=lambda row: int(row["seller_rank"]))[:20]
    values = [float(row["gmv_brl"]) for row in rows]
    ids = [row["seller_id"] for row in rows]
    short = ids
    for width in (8, 12, 16, 20, 24):
        labels = [f"{sid[:width]}…{sid[-4:]}" for sid in ids]
        if len(set(labels)) == len(ids):
            short = labels
            break
    y = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(12.1, 9.3))
    fig.subplots_adjust(left=.20 if max(map(len, short)) <= 17 else .29, right=.92, top=.82, bottom=.15)
    style._header(fig, "商品 GMV 排名前 20 的商家", MAIN)
    style._style_axes(axis, "x")
    bars = axis.barh(y, values, height=.67, color=[style.TEAL if i < 5 else style.BLUE for i in y])
    axis.bar_label(bars, labels=[f"{v:,.2f}" for v in values], padding=6, fontsize=8.5)
    axis.set_ylim(-.7, len(rows) - .3)
    axis.set_yticks(y, [f"{i + 1:02}   {label}" for i, label in enumerate(short)], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, max(values) * 1.23)
    axis.set_xlabel("商家商品 GMV（BRL）")
    _axis_number(axis, "x")
    _footer(fig, "按商家商品 GMV 降序。图片使用缩写标识，完整商家 ID 与排名见 CSV。")
    style._save(fig, path)


def _concentration_curve(rows, path, lorenz=False):
    mode = "lorenz" if lorenz else "pareto"
    rows = sorted((row for row in _scope(rows) if row["seller_scope"] == "active" and row["curve_type"] == mode),
                  key=lambda row: int(row["seller_count"]))
    xs = np.array([float(row["seller_share_pct"]) for row in rows])
    ys = np.array([float(row["cumulative_gmv_pct"]) for row in rows])
    fig, axis = plt.subplots(figsize=(11.5, 6.4))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.80, bottom=0.21)
    title = "商家商品 GMV 的 Lorenz 曲线" if lorenz else "商家商品 GMV 的帕累托曲线"
    style._header(fig, title, f"{MAIN} · 有效成交商家 {int(rows[-1]['seller_count']):,} 家")
    style._style_axes(axis, "both")
    color = style.TEAL if lorenz else style.BLUE
    axis.plot([0, 100], [0, 100], color=style.MUTED, linestyle="--", linewidth=1, label="均匀贡献基准")
    axis.fill_between(xs, ys, xs, color=color, alpha=.13)
    axis.plot(xs, ys, color=color, linewidth=2.7,
              label="从低 GMV 商家开始" if lorenz else "从高 GMV 商家开始")
    if lorenz:
        gini = 1 - 2 * np.trapezoid(ys / 100, xs / 100)
        axis.text(.05, .79, f"Gini = {gini:.4f}", transform=axis.transAxes,
                  bbox={"facecolor": "white", "edgecolor": style.GRID, "pad": 8}, fontsize=11)
    else:
        at = next((idx for idx, value in enumerate(ys) if value >= 80), len(ys) - 1)
        axis.axhline(80, color=style.AMBER, linewidth=1, linestyle=":")
        axis.scatter(xs[at], ys[at], color=style.AMBER, s=38, zorder=4)
        axis.annotate(f"{int(rows[at]['seller_count']):,} 家（{xs[at]:.2f}%）\n达到约 80% GMV",
                      (xs[at], ys[at]), xytext=(14, -33), textcoords="offset points",
                      color=style.AMBER, fontsize=10)
        top20_count = (int(rows[-1]["seller_count"]) + 4) // 5
        top20_index = next(i for i, row in enumerate(rows) if int(row["seller_count"]) >= top20_count)
        axis.text(.97, .14, f"前 20% 商家贡献 {ys[top20_index]:.2f}%", transform=axis.transAxes, ha="right",
                  bbox={"facecolor": "white", "edgecolor": style.GRID, "pad": 8}, fontsize=10)
    axis.set(xlim=(0, 100), ylim=(0, 103), xlabel="累计商家占比", ylabel="累计商品 GMV 占比")
    _axis_percent(axis, "x")
    _axis_percent(axis)
    axis.legend(loc="upper left" if not lorenz else "lower right", frameon=False)
    _footer(fig, "分母为主窗口有效成交商家及其商品 GMV。曲线描述 Olist 样本内交易贡献。")
    style._save(fig, path)


def _monthly(rows, path):
    rows = sorted(_scope(rows), key=lambda row: row["purchase_month"])
    months = [row["purchase_month"] for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(14.5, 7.7),
                            gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.125, right=0.96, top=0.77, bottom=0.22, hspace=.21)
    style._header(fig, "平台月度商品 GMV 与活跃商家变化", MAIN)
    for axis, field, label, color in (
        (axes[0], "gmv_brl", "商品 GMV（BRL）", style.BLUE),
        (axes[1], "active_sellers", "活跃商家（家）", style.TEAL),
    ):
        style._style_axes(axis)
        values = np.array([_number(row[field]) for row in rows])
        complete = np.array([row["coverage_status"] == "complete" for row in rows])
        for index in np.flatnonzero(~complete):
            axis.axvspan(index - .49, index + .49, color=NO_DATA, zorder=0)
        axis.plot(x, np.where(complete, values, np.nan), color=color, linewidth=2, marker="o", markersize=4)
        axis.scatter(x[~complete], values[~complete], marker="o", facecolors="none", edgecolors=color, s=48)
        axis.set_ylabel(label)
        _axis_number(axis)
    label = Patch(facecolor=NO_DATA, label="覆盖不足")
    axes[0].legend(handles=[label], loc="lower left", bbox_to_anchor=(0, 1.04), frameon=False)
    common._month_axis(axes[1], months)
    axes[1].set_xlabel("下单自然月")
    _footer(fig, "活跃商家指该月有至少一笔有效成交的商家。浅灰区仅显示观测点，不连线比较。")
    style._save(fig, path)


def _waterfall(rows, path):
    pairs = sorted((row for row in _scope(rows) if _enabled(row["comparison_eligible"])),
                   key=lambda row: row["purchase_month"])
    row = pairs[-1]
    components = ("first_contribution_cents", "resumed_contribution_cents", "continuing_growth_cents",
                  "continuing_decline_cents", "stopped_contribution_cents")
    labels = ("首次观测成交", "恢复成交", "持续成交增长", "持续成交下降", "停止成交", "净变化")
    cents = [int(row[key]) for key in components]
    delta = int(row["actual_delta_cents"])
    if sum(cents) != delta:
        raise ValueError("Growth decomposition does not reconcile at cent precision")
    values = np.array(cents) / 100
    after = np.r_[0, np.cumsum(values)]
    fig, axis = plt.subplots(figsize=(13.4, 6.6))
    fig.subplots_adjust(left=0.13, right=0.96, top=0.80, bottom=0.20)
    style._header(fig, "相邻完整月商家商品 GMV 变化拆解",
                  f"{MAIN} · {row['previous_purchase_month']} → {row['purchase_month']}")
    style._style_axes(axis)
    ymax, ymin = max(after), min(after)
    spacing = max(1, (ymax - ymin) * .045)
    axis.axhline(0, color=style.MUTED, linewidth=1)
    for index, value in enumerate(values):
        color = style.TEAL if value >= 0 else RED
        axis.bar(index, abs(value), bottom=min(after[index], after[index + 1]), width=.64, color=color)
        axis.plot([index + .32, index + .68], [after[index + 1]] * 2, color=style.MUTED,
                  linewidth=1, linestyle="--")
        anchor = max(after[index], after[index+1]) if value >= 0 else min(after[index], after[index + 1])
        axis.text(index, anchor + (spacing if value >= 0 else -spacing), f"{value:+,.2f}",
                  ha="center", va="bottom" if value >= 0 else "top", color=color, fontsize=9)
    net = delta / 100
    axis.bar(5, abs(net), bottom=min(0, net), width=.66, color=style.BLUE)
    axis.text(5, net + (spacing if net >= 0 else -spacing), f"{net:+,.2f}", ha="center",
              va="bottom" if net >= 0 else "top", fontsize=10, fontweight="bold", color=style.BLUE)
    axis.set_ylim(ymin - 4 * spacing, ymax + 4 * spacing)
    axis.set_xticks(range(6), labels)
    axis.set_ylabel("累计变动金额（BRL）")
    _axis_number(axis)
    _footer(fig, "五项贡献按商家相邻月份成交状态互斥归类，合计与平台商品 GMV 变化逐分对账。")
    style._save(fig, path)


def _cohort(rows, path):
    rows = _scope(rows)
    months = sorted({row["cohort_month"] for row in rows})
    counts = {row["cohort_month"]: int(row["cohort_sellers"]) for row in rows}
    lookup = {(row["cohort_month"], int(row["month_offset"])): _number(row["active_rate_pct"]) for row in rows}
    periods = list(range(13))
    original = np.array([[lookup.get((month, step), np.nan) for step in periods] for month in months])
    values = original.copy()
    values[:, 0] = np.nan
    fig, axis = plt.subplots(figsize=(14.0, max(7.5, 3.4 + .31 * len(months))))
    fig.subplots_adjust(left=0.17, right=0.94, top=.81, bottom=.16)
    style._header(fig, "商家首次观测成交同期群活跃率", MAIN)
    image = common._matrix(axis, values, [f"{m} · {counts[m]:,} 家" for m in months],
                           [f"M{d}" for d in periods], cmap="GnBu")
    common._cell_text(axis, image, values, size=8.5, precision=1)
    for idx, base in enumerate(original[:, 0]):
        if np.isfinite(base):
            axis.add_patch(Rectangle((-.49, idx - .49), .98, .98, color="#E0EBF8", zorder=2))
            axis.text(0, idx, f"{base:.0f}%", ha="center", va="center", zorder=3,
                      fontweight="bold", fontsize=9)
    common._colorbar(fig, axis, image, "M1–M12 成交活跃率")
    axis.set(xlabel="距首次观测成交后第几个月", ylabel="首次观测成交月份及商家数量")
    _footer(fig, "分母为各队列首次观测到成交的商家数。M0 基线单列，浅灰格为未成熟或覆盖不足。")
    style._save(fig, path)


def _scale_growth(rows, path):
    rows = [row for row in _scope(rows) if _enabled(row["comparison_90d_eligible"])
            and _valid(row, "last_90d_gmv_cents", "growth_90d_pct")]
    x = np.array([int(row["last_90d_gmv_cents"]) / 100 for row in rows])
    y = np.array([float(row["growth_90d_pct"]) for row in rows])
    median = float(np.median(x))
    fig, axis = plt.subplots(figsize=(12.4, 6.7))
    fig.subplots_adjust(left=0.12, right=0.96, top=.80, bottom=.20)
    style._header(fig, "商家规模与双 90 天商品 GMV 变化", f"{MAIN} · {len(rows):,} 家可比较商家")
    style._style_axes(axis, "both")
    axis.scatter(x[y >= 0], y[y >= 0], color=style.TEAL, alpha=.5, edgecolors="none", s=21, label="持平或增长")
    axis.scatter(x[y < 0], y[y < 0], color=style.BLUE, alpha=.46, edgecolors="none", s=21, label="下降")
    axis.axvline(median, color=style.AMBER, linewidth=1.2, linestyle="--", label=f"GMV 中位数 {median:,.2f} BRL")
    axis.axhline(0, color=style.MUTED, linewidth=1)
    axis.set_xscale("symlog", linthresh=100)
    axis.set_yscale("symlog", linthresh=100)
    axis.set_xlim(left=-15)
    axis.set(xlabel="最近 90 天商品 GMV（BRL，分段对数）", ylabel="对比前 90 天的 GMV 变化率（分段对数）")
    _axis_number(axis, "x")
    _axis_percent(axis)
    axis.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    _footer(fig, "仅纳入首单早于或等于前窗起点、且前窗 GMV 为正的商家。横纵近零区域采用线性尺度，远端采用对数尺度。")
    style._save(fig, path)


def _competition(rows, path):
    rows = [row for row in _scope(rows) if _valid(row, "gmv_brl", "hhi") and float(row["gmv_brl"]) > 0]
    groups = (
        ("high_scale_high_hhi", "高规模 · 高集中", RED),
        ("high_scale_low_hhi", "高规模 · 低集中", style.TEAL),
        ("low_scale_high_hhi", "低规模 · 高集中", style.AMBER),
        ("low_scale_low_hhi", "低规模 · 低集中", style.BLUE),
    )
    fig, axis = plt.subplots(figsize=(12.8, 7.0))
    fig.subplots_adjust(left=.12, right=.955, top=.77, bottom=.22)
    style._header(fig, "品类商品 GMV 与商家集中度矩阵", MAIN)
    style._style_axes(axis, "both")
    for code, label, color in groups:
        items = [row for row in rows if row["quadrant"] == code and _enabled(row["eligible"])]
        if items:
            axis.scatter([float(row["gmv_brl"]) for row in items], [float(row["hhi"]) for row in items],
                         s=[22 + 3 * np.sqrt(float(row["sellers"])) for row in items], color=color,
                         alpha=.72, edgecolors="white", linewidth=.4, label=label)
    incomplete = [row for row in rows if not _enabled(row["eligible"])]
    if incomplete:
        axis.scatter([float(row["gmv_brl"]) for row in incomplete], [float(row["hhi"]) for row in incomplete],
                     facecolors="none", edgecolors=style.MUTED, s=33, alpha=.65, label="样本不足或未知品类")
    known = [row for row in rows if _enabled(row["eligible"])]
    threshold = next(row for row in known if _valid(row, "threshold_gmv_brl", "threshold_hhi"))
    gmv_threshold, hhi_threshold = (float(threshold[field]) for field in ("threshold_gmv_brl", "threshold_hhi"))
    axis.axvline(gmv_threshold, color=style.MUTED, linestyle="--", linewidth=1.05)
    axis.axhline(hhi_threshold, color=style.MUTED, linestyle="--", linewidth=1.05)
    tag = max(known, key=lambda row: float(row["hhi"]))
    axis.annotate(tag["category_label"], (float(tag["gmv_brl"]), float(tag["hhi"])),
                  xytext=(10, 8), textcoords="offset points", fontsize=9)
    axis.set_xscale("log")
    axis.set_ylim(-.025, 1.04)
    axis.set(xlabel="品类商品 GMV（BRL，对数刻度）", ylabel="品类内商家 GMV HHI（0–1）")
    _axis_number(axis, "x")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncols=3, frameon=False, fontsize=9)
    _footer(fig, f"象限阈值为商品 GMV {gmv_threshold:,.2f} BRL、HHI {hhi_threshold:.4f}。合格品类点面积随商家数增加。")
    style._save(fig, path)


def _service_quality(rows, intervals, path):
    rows = _scope(rows, strict=True, single=True)
    intervals = _scope(intervals, strict=True, single=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.5))
    fig.subplots_adjust(left=.10, right=.965, top=.76, bottom=.22, wspace=.34)
    style._header(fig, "单商家订单服务质量画像", STRICT)
    specs = (
        ("late", "mean_delivery_days", "late_rate_pct", "平均配送时长（天）", "配送延迟率", style.BLUE),
        ("low_review", "avg_review_score", "low_review_rate_pct", "平均有效评价（分）", "差评率", style.TEAL),
    )
    for axis, (metric, x_key, y_key, xlabel, ylabel, color) in zip(axes, specs):
        style._style_axes(axis, "both")
        metric_rows = [row for row in intervals if row["metric"] == metric and int(row["denominator"]) > 0]
        by_seller = {row["seller_id"]: row for row in metric_rows if _enabled(row["rank_eligible"])}
        selected = [row for row in rows if row["seller_id"] in by_seller and _valid(row, x_key, y_key)]
        x, y = ([float(row[key]) for row in selected] for key in (x_key, y_key))
        counts = np.array([int(by_seller[row["seller_id"]]["denominator"]) for row in selected])
        axis.scatter(x, y, s=15 + 2 * np.sqrt(counts), color=color, alpha=.55,
                     edgecolors="white", linewidth=.4, label=f"{len(selected):,} 家满足排名样本要求")
        pooled = 100 * sum(int(row["numerator"]) for row in metric_rows) / sum(
            int(row["denominator"]) for row in metric_rows
        )
        axis.axhline(pooled, color=style.AMBER, linewidth=1.2, linestyle="--",
                     label=f"全部可评价订单的比例 {pooled:.2f}%")
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.set_ylim(bottom=0)
        if x_key == "avg_review_score":
            axis.set_xlim(1, 5.12)
        else:
            axis.set_xlim(left=0)
        _axis_percent(axis)
        axis.legend(loc="upper right", frameon=False, fontsize=9, markerscale=.65)
    _footer(fig, "严格窗口只使用截至参考日可获得的数据。两图按各指标分母判定样本资格；虚线加权到可评价订单。")
    style._save(fig, path)


def _smoothing(rows, path):
    rows = _scope(rows, strict=True, single=True)
    metrics = (("late", "配送延迟率"), ("low_review", "差评率"))
    scores = [row for row in rows if row["metric"] in {metric for metric, _ in metrics}
              and _valid(row, "raw_rate_pct", "smooth_rate_pct") and int(row["denominator"]) > 0]
    norm = colors.LogNorm(vmin=1, vmax=max(2, max(int(row["denominator"]) for row in scores)))
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.4))
    fig.subplots_adjust(left=.10, right=.88, top=.77, bottom=.22, wspace=.25)
    style._header(fig, "服务质量原始比例与经验贝叶斯平滑比例", STRICT)
    for axis, (metric, label) in zip(axes, metrics):
        style._style_axes(axis, "both")
        data = [row for row in scores if row["metric"] == metric]
        x, y, n = ([float(row[field]) for row in data] for field in
                   ("raw_rate_pct", "smooth_rate_pct", "denominator"))
        axis.plot([0, 100], [0, 100], color=style.MUTED, linestyle="--", linewidth=1)
        im = axis.scatter(x, y, c=n, cmap="viridis", norm=norm, s=19, alpha=.74, linewidth=0)
        axis.set_title(label, loc="left", fontweight="bold")
        axis.set(xlabel="原始比例", ylabel="平滑比例", xlim=(-2, 102), ylim=(-2, 102))
        _axis_percent(axis, "x")
        _axis_percent(axis)
    bar = fig.colorbar(im, cax=fig.add_axes([.91, .23, .014, .52]))
    bar.outline.set_visible(False)
    bar.set_label("可评价订单数（对数色阶）")
    _footer(fig, "包含分母大于零的商家，用于观察低样本比例的收缩。对角线表示平滑值与原始比例一致。")
    style._save(fig, path)


def _segment_contribution(rows, path):
    rows = sorted(_scope(rows, strict=True), key=lambda row: (-int(row["seller_count"]), row["segment_label"]))
    names = [row["segment_label"] for row in rows]
    y = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(12.7, 7.9))
    fig.subplots_adjust(left=.24, right=.88, top=.76, bottom=.20)
    style._header(fig, "商家经营分层人数与商品 GMV 贡献", STRICT)
    style._style_axes(axis, "x")
    maximum = 0
    for key, color, label, offset in (
        ("seller_share_pct", style.BLUE, "商家占比", -.17),
        ("gmv_share_pct", style.TEAL, "商品 GMV 贡献率", .17),
    ):
        values = [_number(row[key]) for row in rows]
        maximum = max(maximum, np.nanmax(values))
        bars = axis.barh(y + offset, values, height=.30, color=color, label=label)
        axis.bar_label(bars, labels=[f"{value:.2f}%" + (f" · {int(row['seller_count']):,} 家"
                                    if key == "seller_share_pct" else "") if np.isfinite(value) else ""
                                    for row, value in zip(rows, values)], padding=5, fontsize=9)
    axis.set_yticks(y, names)
    axis.invert_yaxis()
    axis.set_xlim(0, max(1, maximum * 1.28))
    axis.set_xlabel("商家或商品 GMV 占比")
    _axis_percent(axis, "x")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2, frameon=False)
    _footer(fig, "商家分母为目录中的全部商家记录，经营分层互斥。GMV 分母为严格窗口商品 GMV，独立于服务标签。")
    style._save(fig, path)


def _topsis(scores, sensitivity, path):
    scores = [row for row in _scope(scores, strict=True) if _enabled(row["eligible"]) and _valid(row, "score")]
    sensitivity = {row["evaluation"]: row for row in sensitivity}
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 6.5))
    fig.subplots_adjust(left=.09, right=.965, top=.76, bottom=.23, wspace=.27)
    style._header(fig, "商家绩效 TOPSIS 得分与权重敏感性", STRICT)
    for axis, (evaluation, title, color) in zip(axes, (
        ("operations", "经营能力评价", style.BLUE), ("service", "服务质量评价", style.TEAL)
    )):
        style._style_axes(axis, "both")
        entropy = {row["seller_id"]: float(row["score"]) for row in scores
                   if row["evaluation"] == evaluation and row["method"] == "entropy"}
        equal = {row["seller_id"]: float(row["score"]) for row in scores
                 if row["evaluation"] == evaluation and row["method"] == "equal"}
        sellers = sorted(entropy.keys() & equal.keys())
        axis.scatter([entropy[seller] for seller in sellers], [equal[seller] for seller in sellers],
                     color=color, alpha=.48, s=17, edgecolors="none")
        axis.plot([0, 1], [0, 1], color=style.MUTED, linestyle="--", linewidth=1)
        axis.set(xlabel="熵权 TOPSIS 得分", ylabel="等权 TOPSIS 得分", xlim=(0, 1), ylim=(0, 1))
        axis.set_title(title, loc="left", fontweight="bold")
        check = sensitivity[evaluation]
        rho = _number(check["spearman_rho"])
        rank_note = f"Spearman ρ = {rho:.3f}" if np.isfinite(rho) else "Spearman ρ 无法计算"
        axis.text(.03, .96, f"{len(sellers):,} 家可比商家\n{rank_note}\n"
                  f"前 10% 重合 {int(check['top10_overlap'])}/{int(check['top10_size'])}",
                  transform=axis.transAxes, va="top", fontsize=9,
                  bbox={"facecolor": "white", "edgecolor": style.GRID, "pad": 6})
    _footer(fig, "两图仅比较各自同时具备熵权和等权得分的商家。得分为构造性评价指标，跨图不做直接排名比较。")
    style._save(fig, path)


def _states(rows, path):
    rows = _scope(rows)
    origin = Counter()
    destination = Counter()
    pairs = Counter()
    for row in rows:
        seller_state = row["seller_state"] or "未记录"
        customer_state = row["customer_state"] or "未记录"
        amount = float(row["gmv_brl"])
        origin[seller_state] += amount
        destination[customer_state] += amount
        pairs[seller_state, customer_state] += amount
    starts = sorted(origin, key=lambda key: (-origin[key], key))[:10]
    ends = sorted(destination, key=lambda key: (-destination[key], key))[:12]
    amounts = np.array([[pairs[a, b] / 1000 if (a, b) in pairs else np.nan for b in ends] for a in starts])
    fig, axis = plt.subplots(figsize=(14.3, 8.2))
    fig.subplots_adjust(left=.15, right=.92, top=.81, bottom=.19)
    style._header(fig, "商家州至客户州的商品交易流向", MAIN)
    image = common._matrix(axis, amounts, starts, ends, cmap="GnBu")
    for y, x in np.argwhere(np.isfinite(amounts)):
        value = amounts[y, x]
        axis.text(x, y, f"{value:,.1f}", ha="center", va="center", fontsize=8.7,
                  color="white" if image.norm(value) > .65 else style.NAVY)
        if starts[y] == ends[x]:
            axis.add_patch(Rectangle((x-.49, y-.49), .98, .98, fill=False, linewidth=1.2,
                                     edgecolor=style.BLUE))
    bar = fig.colorbar(image, ax=axis, fraction=.038, pad=.032,
                       format=FuncFormatter(style._format_number))
    bar.outline.set_visible(False)
    bar.set_label("商品 GMV（千 BRL）")
    axis.set(xlabel="客户收货州", ylabel="商家所在州")
    share = np.nansum(amounts) * 1000 / sum(origin.values()) * 100
    _footer(fig, f"按总 GMV 分别选取前 {len(starts)} 个来源州和前 {len(ends)} 个客户州，覆盖 {share:.2f}% 平台 GMV。蓝边为同州交易。")
    style._save(fig, path)


def render_figures(csv_dir: Path, figure_dir: Path) -> list[Path]:
    """Create all fourteen seller-stage figures and return their paths."""
    csv_dir, figure_dir = Path(csv_dir), Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = [figure_dir / name for name in FIGURE_NAMES]

    def read(name):
        return style._read_csv(csv_dir / f"{name}.csv")

    intervals = read("服务质量区间及平滑")
    curves = read("商家集中度曲线")
    with plt.rc_context({
        "font.family": [style._chinese_font(), "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "axes.labelcolor": style.NAVY,
        "axes.titlecolor": style.NAVY,
        "text.color": style.NAVY,
        "xtick.color": style.MUTED,
        "ytick.color": style.MUTED,
        "figure.facecolor": "white",
    }):
        _distribution(read("商家经营总体画像"), paths[0])
        _top_sellers(read("商家GMV排名"), paths[1])
        _concentration_curve(curves, paths[2])
        _concentration_curve(curves, paths[3], lorenz=True)
        _monthly(read("月度集中度"), paths[4])
        _waterfall(read("GMV增长贡献拆解"), paths[5])
        _cohort(read("商家同期群活跃率"), paths[6])
        _scale_growth(read("商家成长性"), paths[7])
        _competition(read("品类竞争指标"), paths[8])
        _service_quality(read("商家服务质量"), intervals, paths[9])
        _smoothing(intervals, paths[10])
        _segment_contribution(read("商家分层画像"), paths[11])
        _topsis(read("TOPSIS得分"), read("TOPSIS敏感性"), paths[12])
        _states(read("商家州际交易流向"), paths[13])
    return paths
