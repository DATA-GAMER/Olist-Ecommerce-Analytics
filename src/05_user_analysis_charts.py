"""Render the eight Olist phase-five charts from validated CSV results."""

import csv
from collections import Counter
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


NAVY = "#172A46"
MUTED = "#4B5B6F"
BLUE = "#2860CA"
TEAL = "#137875"
AMBER = "#9A5617"
GRID = "#DCE4ED"
SOURCE = "数据来源：Olist / ecommerce_analysis · 有效订单为最终状态已送达的订单"
CUTOFF = "主窗口：截至 2018-07-31 的购买 · R 参考日 2018-08-01"

FIGURE_NAMES = (
    "01_用户购买频次分布.png",
    "02_用户消费金额分布.png",
    "03_首次至第二次购买时间分布.png",
    "04_用户GMV累计贡献曲线.png",
    "05_RFM评分分布.png",
    "06_用户分层数量及GMV贡献.png",
    "07_各类型用户消费行为特征.png",
    "08_固定观察窗口复购率.png",
)


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _chinese_font():
    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in ("msyh.ttc", "Noto Sans SC (TrueType).otf", "simhei.ttf"):
        path = font_dir / filename
        if path.is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "SimHei"):
        if name in installed:
            return name
    raise RuntimeError("A Chinese font such as Microsoft YaHei or Noto Sans SC is required")


def _format_number(value, _position):
    return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) >= 1 else f"{value:g}"


def _style_axes(axis, grid_axis="y"):
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.tick_params(axis="both", length=0, pad=8)


def _header(fig, title, subtitle=CUTOFF):
    fig.suptitle(title, x=0.072, y=0.956, ha="left", va="top", fontsize=23,
                 fontweight="bold", color=NAVY)
    fig.text(0.072, 0.865, subtitle, fontsize=11, color=MUTED)


def _footer(fig, detail):
    fig.text(0.072, 0.061, detail, fontsize=9, color=MUTED)
    fig.text(0.072, 0.027, SOURCE, fontsize=9, color=MUTED)


def _save(fig, path):
    try:
        fig.savefig(path, dpi=165, facecolor="white")
    finally:
        plt.close(fig)


def _frequency(rows, path):
    frequencies = Counter()
    for row in rows:
        frequencies[min(int(row["order_count"]), 6)] += int(row["user_count"])
    counts = [frequencies[level] for level in range(1, 7)]
    total = sum(counts)
    fig, axis = plt.subplots(figsize=(10.0, 5.7))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.82, bottom=0.22)
    _header(fig, "用户购买频次分布", f"{CUTOFF} · {total:,} 位用户")
    _style_axes(axis)
    axis.set_yscale("log")
    axis.set_ylim(0.8, max(counts) * 3.2)
    axis.yaxis.set_major_formatter(FuncFormatter(_format_number))
    bars = axis.bar(["1", "2", "3", "4", "5", "6+"], counts, width=0.57,
                    color=[BLUE] + [TEAL] * 5)
    for bar, count in zip(bars, counts):
        if count:
            label = f"{count:,} · {count / total:.2%}"
            axis.text(bar.get_x() + bar.get_width() / 2, count * 1.18, label,
                      ha="center", va="bottom", color=NAVY, fontsize=10)
    axis.set_xlabel("每位用户的有效订单数（笔）")
    axis.set_ylabel("用户数（人，对数刻度）")
    _footer(fig, "同一天的不同订单分别计数。6+ 合并展示，逐频次明细见 CSV。")
    _save(fig, path)


def _spend(wide, path):
    amounts = np.array([float(row["total_gmv"]) for row in wide if row["total_gmv"]], dtype=float)
    positives = amounts[amounts > 0]
    median = np.median(amounts) if len(amounts) else None
    missing = len(wide) - len(amounts)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.78, bottom=0.23, wspace=0.31)
    _header(fig, "用户消费金额分布", f"{CUTOFF} · 已知累计商品金额 {len(amounts):,} 人")
    for axis, title in zip(axes, ("原始金额刻度", "正金额的对数刻度")):
        _style_axes(axis)
        axis.set_title(title, loc="left", fontweight="bold", pad=12)
        axis.set_xlabel("每位用户累计商品 GMV（BRL）")
        axis.set_ylabel("用户数（人）")
        axis.yaxis.set_major_formatter(FuncFormatter(_format_number))
    if len(amounts):
        axes[0].hist(amounts, bins=45, color=BLUE, edgecolor="white", linewidth=0.5)
        axes[0].xaxis.set_major_formatter(FuncFormatter(_format_number))
    if len(positives):
        minimum, maximum = positives.min(), positives.max()
        if minimum == maximum:
            minimum, maximum = minimum / 1.2, maximum * 1.2
        bins = np.geomspace(minimum, maximum, 40)
        axes[1].hist(positives, bins=bins, color=TEAL, edgecolor="white", linewidth=0.5)
        axes[1].set_xscale("log")
        axes[1].xaxis.set_major_formatter(FuncFormatter(_format_number))
    if median is not None:
        for axis in axes if median > 0 else axes[:1]:
            axis.axvline(median, color=AMBER, linewidth=1.4, linestyle="--",
                         label=f"中位数 {median:,.2f} BRL")
            axis.legend(loc="upper right", frameon=False)
    zero = int(np.sum(amounts == 0))
    _footer(fig, f"金额为商品 GMV，不含运费。缺失金额 {missing:,} 人；零金额 {zero:,} 人，仅在左图纳入。")
    _save(fig, path)


def _first_repeat(rows, path):
    rows = sorted(rows, key=lambda row: int(row["band_order"]))
    counts = [int(row["user_count"]) for row in rows]
    total = sum(counts)
    labels = ["同日（0 天）" if row["lower_days"] == row["upper_days"] == "0"
              else row["interval_band"] for row in rows]
    fig, axis = plt.subplots(figsize=(11.3, 5.9))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.82, bottom=0.23)
    _header(fig, "首次至第二次购买时间分布", f"{CUTOFF} · {total:,} 位在窗口内复购的用户")
    _style_axes(axis)
    bars = axis.bar(labels, counts, width=0.60, color=TEAL)
    for bar, count in zip(bars, counts):
        if total:
            axis.text(bar.get_x() + bar.get_width() / 2, count + max(counts) * 0.025,
                      f"{count:,}\n{count / total:.1%}", ha="center", va="bottom",
                      fontsize=9, color=NAVY)
    axis.set_ylim(0, max(counts, default=0) * 1.24 or 1)
    axis.yaxis.set_major_formatter(FuncFormatter(_format_number))
    axis.set_xlabel("首次与第二次有效购买间隔（天）")
    axis.set_ylabel("复购用户数（人）")
    _footer(fig, "比例分母为已观察到第二次有效购买的用户。同日第二单计作 0 天。")
    _save(fig, path)


def _contribution(rows, path):
    observed = {int(row["top_user_pct"]): float(row["gmv_share_pct"])
                for row in rows if row["gmv_share_pct"]}
    observed.setdefault(0, 0.0)
    points = sorted(observed)
    values = [observed[level] for level in points]
    fig, axis = plt.subplots(figsize=(10.5, 6.0))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.82, bottom=0.21)
    _header(fig, "用户 GMV 累计贡献曲线")
    _style_axes(axis, "both")
    axis.fill_between(points, values, color=BLUE, alpha=0.12)
    axis.plot(points, values, color=BLUE, linewidth=2.6, label="按用户 GMV 从高到低累计")
    axis.plot([0, 100], [0, 100], linestyle="--", color=MUTED, linewidth=1, label="均匀贡献基准")
    marks = [level for level in (1, 5, 10, 20) if level in observed]
    axis.scatter(marks, [observed[level] for level in marks], color=TEAL, zorder=3, s=28)
    if marks:
        summary = "    ".join(f"前 {level}% → {observed[level]:.2f}%" for level in marks)
        axis.text(0.98, 0.12, summary, transform=axis.transAxes, ha="right",
                  color=NAVY, fontsize=10,
                  bbox={"facecolor": "white", "edgecolor": GRID, "pad": 8})
    axis.set(xlim=(0, 100), ylim=(0, 103), xlabel="累计最高消费用户占比", ylabel="累计商品 GMV 贡献率")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.legend(loc="upper left", frameon=False)
    detail = ("分母为主窗口的完整商品 GMV。用户数以向上取整确定各分位覆盖。"
              if len(points) > 1 else "完整商品 GMV 不可计算，累计贡献率留空。")
    _footer(fig, detail)
    _save(fig, path)


def _score_distribution(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.7), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.23, wspace=0.20)
    _header(fig, "RFM 评分分布", f"{CUTOFF} · {len(rows):,} 位有效用户")
    levels = list(range(1, 6))
    unavailable = []
    descriptors = (
        ("r_score", "R · 最近购买", BLUE),
        ("f_score", "F · 购买频次", TEAL),
        ("m_score", "M · 累计 GMV", AMBER),
    )
    for axis, (column, title, color) in zip(axes, descriptors):
        scores = Counter(int(row[column]) for row in rows if row[column])
        total = sum(scores[level] for level in levels)
        unavailable.append(len(rows) - total)
        shares = [100 * scores[level] / total if total else 0 for level in levels]
        _style_axes(axis)
        bars = axis.bar(levels, shares, width=0.64, color=color)
        for bar, share in zip(bars, shares):
            axis.text(bar.get_x() + bar.get_width() / 2, share + 2.2, f"{share:.2f}%",
                      ha="center", va="bottom", color=NAVY, fontsize=8)
        axis.set_title(title, loc="left", fontweight="bold", pad=12)
        axis.set_xticks(levels)
        axis.set_xlabel("RFM 分数（分）")
        axis.set_ylim(0, 109)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[0].set_ylabel("有效评分用户占比")
    _footer(fig, "各维度分母为该维度可评分用户。不可评分人数 "
            f"R {unavailable[0]:,}、F {unavailable[1]:,}、M {unavailable[2]:,}。")
    _save(fig, path)


def _segment_contribution(rows, path):
    rows = sorted(rows, key=lambda row: int(row["segment_priority"]))
    labels = [row["segment_label"] for row in rows]
    positions = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(11.6, 6.9))
    fig.subplots_adjust(left=0.22, right=0.89, top=0.80, bottom=0.21)
    _header(fig, "用户分层人数占比与 GMV 贡献")
    _style_axes(axis, "x")
    series = (
        ("user_share_pct", "用户占比", BLUE, -0.18),
        ("gmv_share_pct", "GMV 贡献率", TEAL, 0.18),
    )
    max_value = 0
    for column, title, color, shift in series:
        values = [float(row[column]) if row[column] else np.nan for row in rows]
        bars = axis.barh(positions + shift, values, height=0.31, color=color, label=title)
        text = [
            f"{value:.2f}%" + (f"  ({int(row['user_count']):,} 人)" if column == "user_share_pct" else "")
            if np.isfinite(value) else ""
            for row, value in zip(rows, values)
        ]
        axis.bar_label(bars, labels=text, padding=5, fontsize=9, color=NAVY)
        max_value = max(max_value, max((value for value in values if np.isfinite(value)), default=0))
    axis.set_xlim(0, max(1, max_value * 1.28))
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("占主窗口用户或 GMV 的比例")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.legend(loc="upper right", bbox_to_anchor=(1, 1.14), ncols=2, frameon=False)
    _footer(fig, "用户分层互斥。人数分母为全部有效用户，GMV 分母为主窗口可对账金额。")
    _save(fig, path)


def _segment_behavior(rows, path):
    rows = sorted(rows, key=lambda row: int(row["segment_priority"]))
    labels = [row["segment_label"] for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.2), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.81, bottom=0.19, hspace=0.44, wspace=0.30)
    _header(fig, "各类型用户消费行为特征")
    metrics = (
        ("avg_gmv_per_customer", "人均商品 GMV（BRL）", BLUE, ",.2f"),
        ("avg_order_count", "人均有效订单（笔）", BLUE, ".2f"),
        ("avg_recency_days", "平均最近购买间隔（天）", BLUE, ".1f"),
        ("avg_delivery_days", "平均物流时长（天）", TEAL, ".2f"),
        ("avg_review_score", "平均订单评分（分）", TEAL, ".2f"),
        ("low_score_order_rate_pct", "低评分订单比例", TEAL, ".2f"),
    )
    positions = np.arange(len(labels))
    for axis, (column, title, color, style) in zip(axes.flat, metrics):
        _style_axes(axis, "x")
        values = [float(row[column]) if row[column] else np.nan for row in rows]
        bars = axis.barh(positions, values, height=0.59, color=color)
        suffix = "%" if column.endswith("_pct") else ""
        axis.bar_label(bars, labels=[f"{value:{style}}{suffix}" if np.isfinite(value) else ""
                                    for value in values], padding=3, fontsize=8, color=NAVY)
        last = max((value for value in values if np.isfinite(value)), default=0)
        axis.set_xlim(0, max(last * 1.30, 1))
        axis.set_yticks(positions, labels)
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold")
        formatter = PercentFormatter(xmax=100, decimals=0) if suffix else FuncFormatter(_format_number)
        axis.xaxis.set_major_formatter(formatter)
    axes[0, 0].invert_yaxis()
    _footer(fig, "时长按有有效配送时长的订单；评分和低评分按有有效评分的订单，低评分为订单均分 ≤ 2。")
    _save(fig, path)


def _fixed_window(rows, path):
    by_horizon = {days: {} for days in (30, 60, 90)}
    overall = {}
    for row in rows:
        days = int(row["horizon_days"])
        if row["is_overall"] == "1":
            overall[days] = row["repeat_rate_pct"]
        else:
            by_horizon[days][row["cohort_month"]] = row
    calendar = []
    for month in {month for series in by_horizon.values() for month in series}:
        year, number = map(int, month.split("-"))
        calendar.append(year * 12 + number - 1)
    months = [f"{month // 12}-{month % 12 + 1:02d}"
              for month in range(min(calendar), max(calendar) + 1)]
    mature_minimum = 100
    mature_rates = [float(row["repeat_rate_pct"]) for series in by_horizon.values()
                    for row in series.values()
                    if row["repeat_rate_pct"] and int(row["eligible_users"]) >= mature_minimum]
    upper_rate = max(1, max(mature_rates, default=0) * 1.16)
    x = np.arange(len(months))
    fig, (rate_axis, count_axis) = plt.subplots(
        2, 1, figsize=(12.9, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]},
    )
    fig.subplots_adjust(left=0.105, right=0.972, top=0.79, bottom=0.25, hspace=0.30)
    overall_text = "  ·  ".join(f"{days} 天 {float(value):.2f}%"
                                for days, value in sorted(overall.items()) if value)
    _header(fig, "固定观察窗口复购率", f"{CUTOFF} · 整体 {overall_text}")
    for axis in (rate_axis, count_axis):
        _style_axes(axis)
    outside_range = set()
    for (days, series), color in zip(by_horizon.items(), (BLUE, TEAL, AMBER)):
        counts = np.array([int(series[m]["eligible_users"]) if m in series else 0 for m in months])
        rates = np.array([float(series[m]["repeat_rate_pct"])
                          if m in series and series[m]["repeat_rate_pct"] else np.nan for m in months])
        rate_axis.plot(x, np.where(counts >= mature_minimum, rates, np.nan), color=color, linewidth=1.75,
                       marker="o", markersize=3.6, label=f"{days} 天")
        small = (counts < mature_minimum) & np.isfinite(rates) & (rates <= upper_rate)
        rate_axis.scatter(x[small], rates[small], facecolors="none", edgecolors=color, s=24)
        for index in np.flatnonzero((counts < mature_minimum) & (rates > upper_rate)):
            repeats = int(series[months[index]]["repeat_users"])
            outside_range.add((index, rates[index], repeats, counts[index]))
        count_axis.plot(x, np.where(counts > 0, counts, np.nan), color=color,
                        linewidth=1.4, marker="o", markersize=2.8)
    for index, rate, repeats, count in sorted(outside_range):
        marker_height = upper_rate * 0.96
        rate_axis.scatter(index, marker_height, marker="^", facecolors="none", edgecolors=AMBER, s=34)
        rate_axis.annotate(f"{rate:.2f}%（{repeats:,}/{count:,}）", (index, marker_height),
                           xytext=(9, 0), textcoords="offset points", va="center",
                           fontsize=9, color=AMBER)
    rate_axis.set_ylim(-upper_rate * 0.035, upper_rate)
    rate_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    rate_axis.set_ylabel("窗口内复购率")
    rate_axis.legend(loc="upper right", ncols=3, frameon=False)
    count_axis.set_yscale("log")
    count_axis.yaxis.set_major_formatter(FuncFormatter(_format_number))
    count_axis.set_ylabel("可观察用户（人，对数）")
    count_axis.set_xlabel("首次观测到有效购买的月份")
    count_axis.set_xticks(x, months, rotation=42, ha="right", fontsize=9)
    _footer(fig, "分母仅含到截止日已观察满相应天数的用户。空心圆为不足 100 人，三角标注超出纵轴的实际值。")
    _save(fig, path)


def render_figures(csv_dir: Path, figure_dir: Path) -> list[Path]:
    """Generate report PNGs and return their paths in report order."""
    csv_dir = Path(csv_dir)
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = [figure_dir / name for name in FIGURE_NAMES]
    segments = _read_csv(csv_dir / "RFM用户分层汇总.csv")

    with plt.rc_context({
        "font.family": [_chinese_font(), "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "text.color": NAVY,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
    }):
        _frequency(_read_csv(csv_dir / "用户购买频次分布.csv"), paths[0])
        _spend(_read_csv(csv_dir / "用户消费行为宽表.csv"), paths[1])
        _first_repeat(_read_csv(csv_dir / "用户首次复购时间分布.csv"), paths[2])
        _contribution(_read_csv(csv_dir / "用户价值集中度.csv"), paths[3])
        _score_distribution(_read_csv(csv_dir / "RFM用户评分明细.csv"), paths[4])
        _segment_contribution(segments, paths[5])
        _segment_behavior(segments, paths[6])
        _fixed_window(_read_csv(csv_dir / "固定观察窗口复购率.csv"), paths[7])

    return paths
