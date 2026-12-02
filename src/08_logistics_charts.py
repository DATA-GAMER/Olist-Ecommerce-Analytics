"""Render the report figures for stage-eight Olist fulfillment analysis."""

from importlib import import_module
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

style = import_module("05_user_analysis_charts")
shared = import_module("06_retention_charts")
seller_style = import_module("07_seller_charts")
plt = style.plt

from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter


MAIN = "历史回看 · 截至 2018-07-31 下单且最终送达"
STRICT = "严格截断 · 截至 2018-07-31 已下单且已确认签收"
LIFECYCLE = "截至 2018-07-31 下单的全状态订单 · 仅展示截至参考日可用的时间"
SOURCE = "数据来源：Olist / ecommerce_analysis · 一笔订单计一次 · 货币单位 BRL"
RED = seller_style.RED
PURPLE = seller_style.PURPLE
GRAY = shared.NO_DATA
NEXT_DAY = pd.Timestamp("2018-08-01")

FIGURE_NAMES = (
    "01_订单生命周期阶段流程图.png",
    "02_各阶段履约时长分布.png",
    "03_实际配送时长及累计分布.png",
    "04_配送准时与超期等级分布.png",
    "05_月度订单量与逾期率趋势.png",
    "06_月度履约阶段时长变化.png",
    "07_州际订单量热力图.png",
    "08_州际配送逾期率热力图.png",
    "09_地理距离与配送时长.png",
    "10_同州与跨州配送效率.png",
    "11_商品品类配送风险排名.png",
    "12_商品重量与运费.png",
    "13_承诺与实际配送周期.png",
    "14_准时与逾期订单阶段时长.png",
    "15_配送超期程度与差评率.png",
    "16_物流经营风险气泡矩阵.png",
    "17_履约异常阶段构成.png",
)

STAGES = (
    ("approval_hours", "下单至审核", "小时", 1, style.BLUE),
    ("handling_hours", "审核至交承运商", "小时", 1, style.TEAL),
    ("shipping_hours", "交承运商至签收", "天", 24, style.AMBER),
    ("fulfillment_hours", "下单至签收", "天", 24, PURPLE),
)
BANDS = ("提前送达", "承诺当日", "超期1–3天", "超期4–7天", "超期8–14天", "超期15天及以上")
BAND_COLORS = (style.BLUE, style.TEAL, "#C99B53", style.AMBER, "#C77359", RED)


def _scope(frame, scope="strict"):
    return frame.loc[frame["analysis_scope"].eq(scope)].copy()


def _output(outputs, name):
    return outputs[name] if name in outputs else outputs[f"{name}.csv"]


def _numbers(frame, column):
    return pd.to_numeric(frame[column], errors="coerce")


def _series(frame, column):
    values = _numbers(frame, column).dropna().to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _percent(axis, side="y", decimals=0):
    formatter = PercentFormatter(xmax=100, decimals=decimals)
    (axis.yaxis if side == "y" else axis.xaxis).set_major_formatter(formatter)


def _number_axis(axis, side="y"):
    formatter = FuncFormatter(style._format_number)
    (axis.yaxis if side == "y" else axis.xaxis).set_major_formatter(formatter)


def _note(fig, detail):
    shared._note(fig, detail, source=SOURCE)


def _lifecycle(frame, path):
    rows = len(frame)
    fig, axis = plt.subplots(figsize=(13.4, 5.6))
    fig.subplots_adjust(left=.075, right=.965, top=.79, bottom=.19)
    style._header(fig, "订单生命周期阶段与时间可用性", LIFECYCLE)
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    stages = (("purchase_time", "订单已下单"), ("approved_time", "订单审核已记录"),
              ("carrier_time", "交承运商已记录"), ("delivery_time", "签收已记录"))
    starts = [.015, .27, .525, .78]
    for i, ((column, name), x) in enumerate(zip(stages, starts)):
        time = pd.to_datetime(frame[column], errors="coerce")
        count = int((time.notna() & time.lt(NEXT_DAY)).sum())
        box = FancyBboxPatch((x, .42), .20, .34, boxstyle="round,pad=0.01,rounding_size=.024",
                             facecolor="#E9F2FD" if i % 2 == 0 else "#E7F5F2",
                             edgecolor=style.GRID, linewidth=1)
        axis.add_patch(box)
        axis.text(x + .10, .675, name, ha="center", va="center", fontsize=12, color=style.NAVY)
        axis.text(x + .10, .564, f"{count:,} 笔", ha="center", va="center", fontsize=21,
                  color=style.BLUE if i % 2 == 0 else style.TEAL, fontweight="bold")
        axis.text(x + .10, .465, f"{100 * count / rows:.1f}% 的全状态订单",
                  ha="center", va="center", fontsize=10, color=style.MUTED)
        if i + 1 < len(starts):
            axis.annotate("", (starts[i+1] - .008, .59), (x + .211, .59),
                          arrowprops={"arrowstyle": "->", "color": style.MUTED, "lw": 1.2})
    metrics = "   ·   ".join(f"{title}有效 {len(_series(frame, column)):,} 笔"
                           for column, title, _, _, _ in STAGES)
    axis.text(.015, .23, metrics, va="center", fontsize=11, color=style.NAVY)
    _note(fig, "各方框是独立时间记录覆盖量，非必然逐级递减的漏斗。缺失记录不会自动推定为未处理。")
    style._save(fig, path)


def _stage_distributions(frame, path):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.5))
    fig.subplots_adjust(left=.10, right=.96, top=.79, bottom=.16, hspace=.52, wspace=.28)
    style._header(fig, "各阶段订单履约时长分布", STRICT)
    for axis, (column, name, unit, divisor, color) in zip(axes.flat, STAGES):
        style._style_axes(axis)
        values = _series(frame, column) / divisor
        values = values[values >= 0]
        maximum = max(1., np.max(values))
        bins = np.geomspace(1, maximum + 1.001, 42) - 1
        axis.hist(values, bins=bins, color=color, edgecolor="white", linewidth=.48)
        median, p90 = np.quantile(values, [.5, .9])
        axis.axvline(median, color=style.NAVY, linestyle="--", lw=1.15,
                     label=f"中位数 {median:,.2f} {unit}")
        axis.axvline(p90, color=RED, linestyle=":", lw=1.30, label=f"P90 {p90:,.2f} {unit}")
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlim(left=0)
        axis.set(xlabel=f"{name}时长（{unit}，分段对数）", ylabel="订单（笔）")
        axis.set_title(f"{name}  ·  {len(values):,} 笔", loc="left", fontsize=11, fontweight="bold")
        axis.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", fontsize=9)
        _number_axis(axis)
        _number_axis(axis, "x")
    _note(fig, "各阶段使用自身有效时长样本，0 保留。横轴近零使用线性刻度，其余采用对数刻度。")
    style._save(fig, path)


def _delivery_distribution(frame, path):
    values = np.sort(_series(frame, "actual_delivery_days"))
    median, p90, p95 = np.quantile(values, [.50, .90, .95])
    probabilities = np.arange(1, len(values)+1) / len(values) * 100
    fig, (frequency, cumulative) = plt.subplots(1, 2, figsize=(13.3, 6.4))
    fig.subplots_adjust(left=.105, right=.955, top=.76, bottom=.22, wspace=.33)
    style._header(fig, "实际配送时长及累计送达分布", f"{STRICT} · {len(values):,} 笔可观测")
    for axis in (frequency, cumulative):
        style._style_axes(axis)
        axis.set_xlabel("实际配送时长（天）")
        _number_axis(axis, "x")
    frequency.hist(values, bins=45, color=style.BLUE, edgecolor="white", linewidth=.5)
    frequency.set_ylabel("订单（笔）")
    frequency.set_title("实际订单分布", loc="left", fontweight="bold")
    _number_axis(frequency)
    cumulative.step(values, probabilities, where="post", color=style.TEAL, linewidth=2.15)
    cumulative.set_ylabel("累计订单占比")
    cumulative.set_title("累计分布", loc="left", fontweight="bold")
    cumulative.set_ylim(0, 105)
    _percent(cumulative)
    for name, value, color in zip(("P50", "P90", "P95"), (median, p90, p95),
                                  (style.NAVY, style.AMBER, RED)):
        cumulative.axvline(value, color=color, linestyle=":", linewidth=1.25,
                           label=f"{name} {value:,.1f} 天")
    cumulative.legend(loc="lower right", frameon=False)
    _note(fig, "仅纳入实际配送时长可计算的订单。保留完整观测范围；累计占比是描述性分布。")
    style._save(fig, path)


def _delay_severity(frame, path):
    days = _numbers(frame, "delivery_delay_days")
    covered = days.dropna()
    bands = pd.cut(covered, [-np.inf, -1, 0, 3, 7, 14, np.inf], labels=BANDS)
    counts = bands.value_counts(sort=False).reindex(BANDS, fill_value=0).to_numpy()
    total = int(counts.sum())
    ratios = 100 * counts / total
    fig, axis = plt.subplots(figsize=(12.0, 6.5))
    fig.subplots_adjust(left=.115, right=.955, top=.80, bottom=.22)
    style._header(fig, "配送准时与超期等级", f"{STRICT} · {total:,} 笔可判定")
    style._style_axes(axis)
    bars = axis.bar(BANDS, ratios, color=BAND_COLORS, width=.65)
    axis.bar_label(bars, labels=[f"{rate:.2f}%\n{count:,} 笔" for rate, count in zip(ratios, counts)],
                   padding=4, fontsize=10, color=style.NAVY)
    axis.set(ylim=(0, max(ratios) * 1.20), xlabel="实际签收日相对承诺日期", ylabel="占可判定订单比例")
    _percent(axis)
    _note(fig, f"逾期按自然日，正值为超期；超期至少 8 天归入严重逾期。缺少可判定日期 {int(days.isna().sum()):,} 笔。")
    style._save(fig, path)


def _month_data(outputs):
    frame = _scope(_output(outputs, "月度物流履约指标"), scope="main")
    frame = frame.loc[frame["month_basis"].eq("purchase")
                      & frame["month"].astype(str).str[:7].le("2018-07")].sort_values("month")
    return frame, frame["month"].astype(str).str[:7].tolist()


def _complete_mask(frame):
    return frame["observation_status"].isin({"complete", "数据日期覆盖完整"}).to_numpy()


def _monthly_line(axis, frame, column, color, complete):
    x = np.arange(len(frame))
    values = _numbers(frame, column).to_numpy(dtype=float)
    style._style_axes(axis)
    for i in np.flatnonzero(~complete):
        axis.axvspan(i - .48, i + .48, color=GRAY, zorder=0)
    axis.plot(x, np.where(complete, values, np.nan), color=color, linewidth=1.9,
              marker="o", markersize=4)
    known_full = values[complete & np.isfinite(values)]
    ceiling = max(1., float(known_full.max()) * 1.17) if known_full.size else np.inf
    partial = ~complete & np.isfinite(values)
    shown = partial & (values <= ceiling)
    axis.scatter(x[shown], values[shown], facecolors="none", edgecolors=color, s=36, linewidth=.95)
    if np.isfinite(ceiling):
        marker_y = ceiling * .96
        for number, index in enumerate(np.flatnonzero(partial & (values > ceiling))):
            axis.scatter(index, marker_y, marker="^", facecolors="none",
                         edgecolors=color, linewidths=1., s=35, zorder=4)
            suffix = "%" if column == "late_rate_pct" else ""
            axis.annotate(f"{values[index]:,.1f}{suffix}", (index, marker_y),
                          xytext=(5, -2 - 13 * (number % 2)), textcoords="offset points",
                          va="top", fontsize=8.3, color=color)
        axis.set_ylim(0, ceiling)


def _monthly_volume(outputs, path):
    frame, months = _month_data(outputs)
    complete = _complete_mask(frame)
    fig, axes = plt.subplots(2, 1, figsize=(14.0, 7.5), sharex=True)
    fig.subplots_adjust(left=.115, right=.96, top=.78, bottom=.22, hspace=.22)
    style._header(fig, "月度有效订单量与配送逾期率", MAIN)
    for axis, (column, title, color) in zip(axes, (
        ("order_count", "订单（笔）", style.BLUE), ("late_rate_pct", "配送逾期率", style.TEAL)
    )):
        _monthly_line(axis, frame, column, color, complete)
        axis.set_ylabel(title)
        if column == "late_rate_pct":
            _percent(axis, decimals=1)
        else:
            _number_axis(axis)
    axes[0].legend(handles=[Patch(facecolor=GRAY, label="覆盖不足或待确认")],
                   loc="lower left", bbox_to_anchor=(0, 1.03), frameon=False)
    shared._month_axis(axes[1], months)
    axes[1].set_xlabel("下单自然月")
    _note(fig, "逾期率分母为签收日与承诺日可比较的订单。浅灰为覆盖不足，三角标注超出完整月份纵轴的实际值。")
    style._save(fig, path)


def _monthly_stages(outputs, path):
    frame, months = _month_data(outputs)
    complete = _complete_mask(frame)
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.0), sharex=True)
    fig.subplots_adjust(left=.09, right=.965, top=.77, bottom=.24, hspace=.39, wspace=.29)
    style._header(fig, "月度履约阶段时长变化", MAIN)
    specs = (("approval_mean_hours", "下单至审核均值", style.BLUE),
             ("handling_mean_hours", "审核至交承运商均值", style.TEAL),
             ("shipping_mean_hours", "交承运商至签收均值", style.AMBER),
             ("fulfillment_p50_hours", "下单至签收中位数", PURPLE))
    for axis, (column, title, color) in zip(axes.flat, specs):
        _monthly_line(axis, frame, column, color, complete)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11)
        axis.set_ylabel("时长（小时）")
        _number_axis(axis)
    for axis in axes[1]:
        shared._month_axis(axis, months, step=3)
        axis.set_xlabel("下单自然月")
    _note(fig, "各阶段以具有有效时长的订单为分母。浅灰为覆盖不足，三角标注超出完整月份纵轴的实际值。")
    style._save(fig, path)


def _routes(outputs):
    frame = _scope(_output(outputs, "州际运输线路"))
    frame = frame.loc[frame["seller_state"].astype(str).str.fullmatch("[A-Z]{2}")
                      & frame["customer_state"].astype(str).str.fullmatch("[A-Z]{2}")].copy()
    fields = ("orders", "evaluable_orders", "late_rate_pct")
    for field in fields:
        frame[field] = _numbers(frame, field)
    source = frame.groupby("seller_state")["orders"].sum().nlargest(10).index.tolist()
    destination = frame.groupby("customer_state")["orders"].sum().nlargest(12).index.tolist()
    return frame, source, destination


def _route_matrix(outputs, path, show_rate=False):
    frame, source, destination = _routes(outputs)
    count = frame.pivot(index="seller_state", columns="customer_state", values="orders")
    orders = count.reindex(index=source, columns=destination).to_numpy(dtype=float)
    evaluated = (frame.pivot(index="seller_state", columns="customer_state", values="evaluable_orders")
                 .reindex(index=source, columns=destination).to_numpy(dtype=float))
    if show_rate:
        risk = _scope(_output(outputs, "物流风险矩阵"))
        min_sample = int(_series(risk.loc[risk["entity_type"].eq("route")], "min_sample")[0])
        rate = frame.pivot(index="seller_state", columns="customer_state", values="late_rate_pct")
        values = rate.reindex(index=source, columns=destination).to_numpy(dtype=float)
        values[evaluated < min_sample] = np.nan
    else:
        values = orders
    fig, axis = plt.subplots(figsize=(14.0, 8.7))
    fig.subplots_adjust(left=.12, right=.925, top=.80, bottom=.17)
    title = "州际线路的配送逾期率" if show_rate else "商家州至客户州的订单量"
    style._header(fig, title, STRICT)
    image = shared._matrix(axis, values, source, destination, cmap="OrRd" if show_rate else "Blues")
    if show_rate:
        shared._cell_text(axis, image, values, counts=evaluated, size=8, precision=1)
        shared._colorbar(fig, axis, image, "配送逾期率")
        note = f"仅单商家、两端州已知。第二行为可判定订单数，灰格为无记录或未达 {min_sample} 笔门槛。"
    else:
        for y, x in np.argwhere(np.isfinite(values)):
            value = values[y, x]
            axis.text(x, y, f"{value:,.0f}", ha="center", va="center", fontsize=8.5,
                      color="white" if image.norm(value) > .65 else style.NAVY)
        bar = fig.colorbar(image, ax=axis, fraction=.038, pad=.033,
                           format=FuncFormatter(style._format_number))
        bar.outline.set_visible(False)
        bar.set_label("订单（笔）")
        coverage = np.nansum(orders) / frame["orders"].sum() * 100
        note = f"仅单商家、两端州已知。前 {len(source)} 个来源州与前 {len(destination)} 个收货州覆盖这类订单的 {coverage:.2f}%。"
    axis.set(xlabel="客户收货州", ylabel="商家所在州")
    _note(fig, note)
    style._save(fig, path)


def _positive_pairs(frame, x_key, y_key, x_positive=False):
    x, y = (_numbers(frame, key) for key in (x_key, y_key))
    keep = (x > 0 if x_positive else x >= 0) & (y >= 0) & np.isfinite(x) & np.isfinite(y)
    return x.loc[keep].to_numpy(dtype=float), y.loc[keep].to_numpy(dtype=float)


def _density(frame, path, weight=False):
    x_key, y_key = (("weight_g", "freight_amount") if weight else
                    ("distance_km", "actual_delivery_days"))
    x, y = _positive_pairs(frame, x_key, y_key, x_positive=weight)
    if weight:
        x /= 1000
    ymax = np.quantile(y, .99)
    shown = y <= ymax
    fig, axis = plt.subplots(figsize=(12.5, 6.9))
    fig.subplots_adjust(left=.105, right=.91, top=.79, bottom=.21)
    title = "商品重量代理与订单运费" if weight else "地理距离代理与订单配送时长"
    style._header(fig, title, f"{STRICT} · {len(x):,} 笔两项均可观测")
    style._style_axes(axis)
    image = axis.hexbin(x[shown], y[shown], gridsize=55, mincnt=1, bins="log", cmap="GnBu",
                        linewidths=.1, xscale="log" if weight else "linear")
    cut = pd.qcut(x, 10, duplicates="drop")
    medians = (pd.DataFrame({"x": x, "y": y, "bin": cut}).groupby("bin", observed=True)
               .agg(x=("x", "median"), y=("y", "median")).sort_values("x"))
    axis.plot(medians["x"], medians["y"], color=RED, lw=2, marker="o", markersize=3.6,
              label="横轴分位组中位数")
    axis.set_ylim(0, max(ymax*1.03, 1))
    axis.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=style.GRID)
    axis.set(xlabel="订单商品总重量（kg，对数）" if weight else "邮编前缀质心直线距离（km）",
             ylabel="订单运费（BRL）" if weight else "实际配送时长（天）")
    _number_axis(axis, "x")
    _number_axis(axis)
    bar = fig.colorbar(image, ax=axis, fraction=.044, pad=.035)
    bar.outline.set_visible(False)
    bar.set_label("每个格的订单数（对数色阶）")
    unit = "BRL" if weight else "天"
    qualifier = "重量为商品重量之和" if weight else "距离仅用于单商家且两端地理数据有效"
    _note(fig, f"{qualifier}。纵轴绘至 P99（{ymax:,.2f} {unit}），{int((~shown).sum()):,} 笔仅在底表及中位数线保留。")
    style._save(fig, path)


def _within_between(outputs, path):
    frame = _scope(_output(outputs, "同州与跨州物流差异")).set_index("route_type")
    keys = ["same_state", "interstate"]
    selected = frame.loc[keys].reset_index()
    labels = ("同州订单", "跨州订单")
    positions = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 6.1))
    fig.subplots_adjust(left=.10, right=.955, top=.76, bottom=.21, wspace=.27)
    style._header(fig, "同州与跨州订单的配送效率", STRICT)
    for axis in axes:
        style._style_axes(axis)
    for column, label, offset, color in (("median_delivery_days", "中位数", -.16, style.BLUE),
                                          ("p90_delivery_days", "P90", .16, style.TEAL)):
        values = _series(selected, column)
        bars = axes[0].bar(positions + offset, values, width=.29, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    axes[0].legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("实际配送时长（天）")
    axes[0].set_ylim(0, max(_series(selected, "p90_delivery_days")) * 1.18)
    rates = _series(selected, "late_rate_pct")
    bars = axes[1].bar(positions, rates, width=.47, color=[style.BLUE, style.TEAL])
    axes[1].bar_label(bars, labels=[f"{rate:.2f}%\n{int(n):,} 笔可判定"
                                   for rate, n in zip(rates, selected["evaluable_orders"])],
                      padding=4, fontsize=9)
    axes[1].set_ylabel("配送逾期率")
    _percent(axes[1], decimals=1)
    axes[1].set_ylim(0, max(rates) * 1.36)
    for axis in axes:
        axis.set_xticks(positions, labels)
    left, right = (int(value) for value in selected["orders"])
    _note(fig, f"仅纳入单商家且州已知的订单。同州 {left:,}、跨州 {right:,} 笔；各指标仅使用可评价记录。")
    style._save(fig, path)


def _category_ranks(outputs, path):
    risk = _scope(_output(outputs, "物流风险矩阵"))
    risk = risk.loc[risk["entity_type"].eq("category")
                    & _numbers(risk, "eligible").fillna(0).astype(bool)].copy()
    risk["late_rate_pct"] = _numbers(risk, "late_rate_pct")
    rows = risk.sort_values(["late_rate_pct", "orders", "entity_key"],
                           ascending=[False, False, True]).head(11)
    positions = np.arange(len(rows))
    rates, low, high = (_series(rows, key) for key in ("late_rate_pct", "late_ci_low_pct", "late_ci_high_pct"))
    colors = np.where(rows["risk_class"].eq("high_scale_high_risk"), RED, style.BLUE)
    reference = float(rows["rate_threshold_pct"].iloc[0])
    threshold = int(rows["min_sample"].iloc[0])
    fig, axis = plt.subplots(figsize=(13.3, 8.4))
    fig.subplots_adjust(left=.245, right=.94, top=.80, bottom=.18)
    style._header(fig, "主要商品品类配送风险排名", STRICT)
    style._style_axes(axis, "x")
    axis.hlines(positions, low, high, color=colors, linewidth=2.3)
    axis.scatter(rates, positions, color=colors, zorder=3, s=35)
    axis.axvline(reference, color=style.AMBER, linestyle="--", linewidth=1.05,
                 label=f"逾期率阈值 {reference:.2f}%")
    padding = max(high)*.035
    for y, rate, limit, n in zip(positions, rates, high, rows["evaluable_orders"]):
        axis.text(limit + padding, y, f"{rate:.1f}%  ·  {int(n):,} 笔",
                  va="center", fontsize=8.5, color=style.NAVY)
    axis.set_xlim(0, max(high)*1.27)
    axis.set_yticks(positions, [fill(str(label).replace("_", " "), 24, break_long_words=False)
                               for label in rows["entity_label"]])
    axis.invert_yaxis()
    axis.set_xlabel("配送逾期率及 Wilson 95% 区间")
    _percent(axis, "x", decimals=1)
    axis.legend(loc="lower right", frameon=False)
    _note(fig, f"按原始风险率排序，最少 {threshold} 笔可判定订单。红色为风险矩阵同时标记高规模、高风险的品类。")
    style._save(fig, path)


def _promise_comparison(frame, path):
    promised, actual = _positive_pairs(frame, "promised_delivery_days", "actual_delivery_days")
    upper = np.ceil(np.quantile(np.r_[promised, actual], .997))
    shown = (promised <= upper) & (actual <= upper)
    fig, axis = plt.subplots(figsize=(12.6, 7.0))
    fig.subplots_adjust(left=.11, right=.91, top=.79, bottom=.21)
    style._header(fig, "承诺配送周期与实际配送周期", f"{STRICT} · {len(promised):,} 笔两项均有效")
    style._style_axes(axis, "both")
    image = axis.hexbin(promised[shown], actual[shown], gridsize=55, mincnt=1, bins="log",
                        cmap="GnBu", linewidths=.10, extent=(0, upper, 0, upper))
    axis.plot([0, upper], [0, upper], linestyle="--", color=RED, linewidth=1.4,
              label="两者时长相等")
    axis.set(xlim=(0, upper), ylim=(0, upper), xlabel="承诺配送周期（天）",
             ylabel="实际配送周期（天）")
    axis.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=style.GRID)
    bar = fig.colorbar(image, ax=axis, fraction=.046, pad=.035)
    bar.outline.set_visible(False)
    bar.set_label("每个格的订单数（对数色阶）")
    _note(fig, f"横纵轴均显示至 {int(upper)} 天，{int((~shown).sum()):,} 笔仅在底表保留。正式逾期率按承诺日与签收自然日计算。")
    style._save(fig, path)


def _complete_stages(frame, path):
    ordered = frame.loc[_numbers(frame, "order_complete").eq(1)].copy()
    late = _numbers(ordered, "late_delivery_flag")
    orders = (ordered.loc[late.eq(0)], ordered.loc[late.eq(1)])
    fig, axis = plt.subplots(figsize=(12.8, 6.9))
    fig.subplots_adjust(left=.18, right=.94, top=.77, bottom=.20)
    style._header(fig, "准时与逾期订单的完整履约阶段时长", STRICT)
    style._style_axes(axis, "x")
    positions = np.arange(len(STAGES))
    maximum = 0
    for group, offset, color, desc in zip(orders, (-.15, .15), (style.BLUE, RED), ("未逾期", "逾期")):
        values = np.array([np.quantile(_series(group, column) / 24, [.50, .90])
                           for column, *_ in STAGES])
        maximum = max(maximum, values[:,1].max())
        axis.hlines(positions + offset, values[:, 0], values[:, 1], color=color, linewidth=2.25)
        axis.scatter(values[:,0], positions + offset, color=color, s=33,
                     label=f"{desc}（{len(group):,} 笔）", zorder=3)
        for i, (median, p90) in enumerate(values):
            axis.annotate(f"{median:.2f} / {p90:.2f}", (p90, i+offset),
                          xytext=(6,0), textcoords="offset points", va="center", color=color, fontsize=8.5)
    axis.set_xscale("symlog", linthresh=1)
    axis.set_xlim(0, maximum * 1.8)
    axis.set_yticks(positions, [title for _, title, _, _, _ in STAGES])
    axis.invert_yaxis()
    axis.set_xlabel("时长（天，分段对数）")
    _number_axis(axis, "x")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2)
    _note(fig, "仅比较可对账的完整链路。点为中位数，线至 P90，标注为两者数值；组间差异用于过程诊断。")
    style._save(fig, path)


def _reviews(outputs, path):
    frame = _scope(_output(outputs, "配送时效与客户评价"))
    ordered = (frame.loc[frame["dimension"].eq("delay_band")].set_index("group")
               .reindex(BANDS))
    rates, low, high = (_numbers(ordered, key).to_numpy(dtype=float)
                        for key in ("low_review_rate_pct", "low_ci_low_pct", "low_ci_high_pct"))
    n = _numbers(ordered, "reviewed_orders").fillna(0).to_numpy(dtype=float)
    valid = (n > 0) & np.isfinite(rates) & np.isfinite(low) & np.isfinite(high)
    x = np.arange(len(BANDS))
    maximum = max(1, np.nanmax(high))
    fig, axis = plt.subplots(figsize=(12.3, 6.6))
    fig.subplots_adjust(left=.115, right=.955, top=.79, bottom=.22)
    style._header(fig, "配送超期程度与已评价订单差评率", STRICT)
    style._style_axes(axis)
    axis.vlines(x[valid], low[valid], high[valid], color=BAND_COLORS[1], linewidth=2.3)
    axis.scatter(x[valid], rates[valid], color=np.array(BAND_COLORS)[valid], s=40, zorder=3)
    for xi, share, bound, samples in zip(x[valid], rates[valid], high[valid], n[valid]):
        axis.text(xi, bound + maximum*.055, f"{share:.1f}%\n{int(samples):,} 笔已评价",
                  ha="center", va="bottom", fontsize=8.7, color=style.NAVY)
    axis.set(ylim=(0, maximum*1.28), xlabel="实际签收日期相对承诺日期", ylabel="差评率")
    axis.set_xticks(x, BANDS)
    _percent(axis)
    _note(fig, "差评率分母为对应等级且截至参考日已有有效评价的订单。竖线为 Wilson 95% 区间。")
    style._save(fig, path)


def _risk_bubbles(outputs, path):
    rows = _scope(_output(outputs, "物流风险矩阵"))
    rows = rows.loc[rows["entity_type"].eq("route") & _numbers(rows, "eligible").fillna(0).astype(bool)].copy()
    for col in ("orders", "late_rate_pct", "gmv_brl", "scale_threshold", "rate_threshold_pct"):
        rows[col] = _numbers(rows, col)
    gmv_max = rows["gmv_brl"].max()
    sample = int(rows["min_sample"].iloc[0])
    size = lambda value: 18 + 245 * value / gmv_max
    specs = (
        ("high_scale_high_risk", "高规模 · 高风险", RED),
        ("high_scale_low_risk", "高规模 · 低风险", style.TEAL),
        ("low_scale_high_risk", "低规模 · 高风险", style.AMBER),
        ("low_scale_low_risk", "低规模 · 低风险", style.BLUE),
    )
    fig, axis = plt.subplots(figsize=(13.5, 7.4))
    fig.subplots_adjust(left=.12, right=.955, top=.75, bottom=.21)
    style._header(fig, "州际运输线路物流经营风险矩阵", STRICT)
    style._style_axes(axis, "both")
    for key, label, color in specs:
        block = rows.loc[rows["risk_class"].eq(key)]
        axis.scatter(block["orders"], block["late_rate_pct"], s=size(block["gmv_brl"]),
                     color=color, alpha=.68, edgecolors="white", linewidth=.45,
                     label=f"{label}（{len(block)} 条）")
    scale = float(rows["scale_threshold"].iloc[0])
    rate = float(rows["rate_threshold_pct"].iloc[0])
    axis.axvline(scale, color=style.MUTED, linestyle="--", linewidth=1.2)
    axis.axhline(rate, color=style.MUTED, linestyle="--", linewidth=1.2)
    picks = rows.loc[rows["risk_class"].eq("high_scale_high_risk")].nlargest(3, "gmv_brl")
    for i, row in enumerate(picks.itertuples()):
        axis.annotate(row.entity_label, (row.orders, row.late_rate_pct), xytext=(10+(i%2)*12, 22-i*24),
                      textcoords="offset points", fontsize=9, color=style.NAVY,
                      arrowprops={"arrowstyle": "-", "color": style.MUTED, "lw": .65})
    axis.set_xscale("log")
    axis.set(xlabel="有效订单量（笔，对数）", ylabel="配送逾期率")
    axis.set_ylim(bottom=0)
    _number_axis(axis, "x")
    _percent(axis, decimals=1)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2, frameon=False,
                fontsize=9, markerscale=.5)
    _note(fig, f"仅显示至少 {sample} 笔可判定的线路。阈值 {scale:,.0f} 笔 / {rate:.2f}%；高风险还须通过 Wilson 门槛，点面积反映 GMV。")
    style._save(fig, path)


def _anomaly(outputs, path):
    labels = ("无明显阶段异常", "审核阶段异常", "交付承运商阶段异常",
              "运输阶段异常", "多阶段异常", "数据不足无法诊断")
    frame = _scope(_output(outputs, "履约异常阶段诊断")).set_index("diagnosis").reindex(labels)
    counts = _numbers(frame, "order_count").fillna(0).to_numpy(dtype=float)
    share = counts / counts.sum() * 100
    fig, axis = plt.subplots(figsize=(12.4, 7.0))
    fig.subplots_adjust(left=.22, right=.885, top=.80, bottom=.20)
    style._header(fig, "订单履约异常阶段构成", STRICT)
    style._style_axes(axis, "x")
    y = np.arange(len(labels))
    bars = axis.barh(y, share, height=.62, color=[style.BLUE, style.TEAL, "#8BB1C5", style.AMBER, RED, "#94A3B6"])
    axis.bar_label(bars, labels=[f"{ratio:.2f}% · {int(count):,} 笔"
                                for ratio, count in zip(share, counts)], padding=5, fontsize=9)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, max(1, share.max()*1.28))
    axis.set_xlabel("占对应范围订单的比例")
    _percent(axis, "x")
    _note(fig, "每笔订单只进入一个诊断类别。无法诊断单独展示，阶段异常代表相对基准偏长。")
    style._save(fig, path)


def generate_figures(facts: pd.DataFrame, outputs: dict[str, pd.DataFrame],
                     folder: Path) -> list[Path]:
    """Produce the seventeen phase-eight report PNGs in their published order."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / filename for filename in FIGURE_NAMES]
    strict = _scope(facts)
    lifecycle = _scope(facts, "lifecycle")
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
        _lifecycle(lifecycle, paths[0])
        _stage_distributions(strict, paths[1])
        _delivery_distribution(strict, paths[2])
        _delay_severity(strict, paths[3])
        _monthly_volume(outputs, paths[4])
        _monthly_stages(outputs, paths[5])
        _route_matrix(outputs, paths[6])
        _route_matrix(outputs, paths[7], show_rate=True)
        _density(strict, paths[8])
        _within_between(outputs, paths[9])
        _category_ranks(outputs, paths[10])
        _density(strict, paths[11], weight=True)
        _promise_comparison(strict, paths[12])
        _complete_stages(strict, paths[13])
        _reviews(outputs, paths[14])
        _risk_bubbles(outputs, paths[15])
        _anomaly(outputs, paths[16])
    return paths
