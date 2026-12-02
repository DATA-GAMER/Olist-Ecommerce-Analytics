"""Draw the ten Olist phase-six figures from the validated retention exports."""

from collections import Counter
from importlib import import_module
from pathlib import Path
from textwrap import fill

import numpy as np

style = import_module("05_user_analysis_charts")
plt = style.plt

from matplotlib import colors
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter


MAIN_WINDOW = "main_20180731"
CUTOFF = "主窗口：截至 2018-07-31 的购买 · 参考日 2018-08-01"
NO_DATA = "#EEF1F4"
COLORS = (style.BLUE, style.TEAL, style.AMBER, "#735E9B", "#83A6CC",
          "#95A38B", "#69788C", "#BD7C50")
FIGURE_NAMES = (
    "01_Cohort月度购买留存热力图.png",
    "02_Cohort累计复购率热力图.png",
    "03_不同首购队列的留存曲线.png",
    "04_新老购买用户月度贡献堆叠图.png",
    "05_用户生命周期状态变化图.png",
    "06_生命周期状态迁移热力图.png",
    "07_KM累计复购概率及置信区间.png",
    "08_不同复购口径对比图.png",
    "09_首购特征关联效应量图.png",
    "10_品类复购迁移热力图.png",
)


def _number(value):
    return np.nan if value in ("", None) else float(value)


def _in_main(rows):
    return [row for row in rows if row.get("snapshot_id", MAIN_WINDOW) == MAIN_WINDOW]


def _month_axis(axis, months, step=2):
    positions = list(range(0, len(months), step))
    if len(months) - 1 not in positions:
        positions.append(len(months) - 1)
    axis.set_xticks(positions, [months[pos] for pos in positions],
                    rotation=40, ha="right", fontsize=9)
    axis.set_xlim(-0.6, len(months) - 0.4)


def _note(fig, detail, source=style.SOURCE):
    fig.text(0.072, 0.065, detail, fontsize=9, color=style.MUTED)
    fig.text(0.072, 0.030, source, fontsize=9, color=style.MUTED)


def _matrix(axis, values, row_labels, col_labels, cmap="Blues", max_value=None):
    finite = values[np.isfinite(values)]
    limit = max_value if max_value is not None else max(0.1, max(finite, default=0))
    norm = colors.PowerNorm(gamma=0.65, vmin=0, vmax=limit)
    image = axis.imshow(values, aspect="auto", cmap=plt.get_cmap(cmap).with_extremes(bad=NO_DATA), norm=norm)
    axis.set_yticks(range(len(row_labels)), row_labels, fontsize=9)
    axis.set_xticks(range(len(col_labels)), col_labels, fontsize=9)
    axis.set_xticks(np.arange(-.5, len(col_labels), 1), minor=True)
    axis.set_yticks(np.arange(-.5, len(row_labels), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.8)
    axis.tick_params(axis="both", which="both", length=0, pad=7)
    axis.spines[:].set_visible(False)
    return image


def _cell_text(axis, image, values, counts=None, size=8.5, precision=2):
    for y, x in np.argwhere(np.isfinite(values)):
        val = values[y, x]
        text = f"{val:.{precision}f}%"
        if counts is not None:
            text += f"\n{counts[y, x]:,.0f}"
        axis.text(x, y, text, ha="center", va="center", fontsize=size,
                  color="white" if image.norm(val) > 0.65 else style.NAVY)


def _colorbar(fig, axis, image, label, decimals=1):
    bar = fig.colorbar(image, ax=axis, fraction=0.038, pad=0.032,
                       format=PercentFormatter(xmax=100, decimals=decimals))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=6, labelsize=9)
    bar.set_label(label, fontsize=10, labelpad=9)


def _cohort_heatmap(rows, path, cumulative=False):
    cohorts = sorted(_in_main(rows), key=lambda row: row["cohort_month"])
    months = [f"M{offset}" for offset in range(13)]
    values = np.array([[_number(row[month]) for month in months] for row in cohorts])
    marked = values.copy()
    if not cumulative:
        marked[:, 0] = np.nan
    fig, axis = plt.subplots(figsize=(13.8, max(7.8, 3.3 + 0.31 * len(cohorts))))
    fig.subplots_adjust(left=0.18, right=0.94, top=0.82, bottom=0.16)
    title = "Cohort 累计复购率热力图" if cumulative else "Cohort 月度购买留存热力图"
    style._header(fig, title, CUTOFF)
    labels = [f"{row['cohort_month']} · {int(row['cohort_users']):,} 人" for row in cohorts]
    image = _matrix(axis, marked, labels, months, cmap="GnBu" if cumulative else "Blues")
    _cell_text(axis, image, marked)
    if not cumulative:
        for at, base in enumerate(values[:, 0]):
            if np.isfinite(base):
                axis.add_patch(Rectangle((-.49, at - .49), .98, .98, color="#E0EBF8", zorder=2))
                axis.text(0, at, f"{base:.0f}%", ha="center", va="center",
                          fontsize=9, fontweight="bold", color=style.NAVY, zorder=3)
    axis.set_xlabel("首购后第几个月（自然月）")
    axis.set_ylabel("首次观测购买月份及队列人数")
    _colorbar(fig, axis, image, "累计复购率" if cumulative else "M1–M12 购买留存率")
    note = ("累计复购率以首购队列为分母，至目标月末已出现第二笔有效订单即计入，含同日订单。灰格为不可比。"
            if cumulative else "留存率以各首购队列为分母，当月每位用户只计一次。M0 基线单列，灰色空格为不可比。")
    _note(fig, note)
    style._save(fig, path)


def _retention_curves(rows, path):
    cohorts = sorted(_in_main(rows), key=lambda row: row["cohort_month"])
    active = [row for row in cohorts if int(row["cohort_users"]) >= 500
              and sum(bool(row[f"M{i}"]) for i in range(1, 13)) >= 3]
    if not active:
        active = [row for row in cohorts if row["M1"]]
    if not active:
        raise ValueError("No cohort has observable retention after M0")
    indices = np.linspace(0, len(active) - 1, min(4, len(active)), dtype=int)
    fig, axis = plt.subplots(figsize=(11.5, 6.0))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.80, bottom=0.20)
    style._header(fig, "不同首购队列的月度购买留存曲线", CUTOFF)
    style._style_axes(axis)
    periods = list(range(1, 13))
    for index, color in zip(indices, COLORS):
        row = active[index]
        axis.plot(periods, [_number(row[f"M{month}"]) for month in periods], color=color,
                  linewidth=2, marker="o", markersize=4,
                  label=f"{row['cohort_month']}（{int(row['cohort_users']):,} 人）")
    axis.set_xticks(periods, [f"M{period}" for period in periods])
    axis.set(xlabel="首购后第几个月（自然月）", ylabel="购买留存率", ylim=(0, None))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    axis.legend(loc="upper right", frameon=False, ncols=2, fontsize=9)
    _note(fig, "所有可观察队列在 M0 的购买留存率为 100%。曲线仅连接后续可比月份，候选队列按首购时间均匀选取。")
    style._save(fig, path)


def _monthly_contribution(rows, path):
    rows = sorted(_in_main(rows), key=lambda row: row["purchase_month"])
    months = [row["purchase_month"] for row in rows]
    x = np.arange(len(months))
    fig, (money, people) = plt.subplots(2, 1, figsize=(14.5, 7.4), sharex=True,
                                        gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.13, right=0.97, top=0.78, bottom=0.23, hspace=0.20)
    style._header(fig, "新老购买用户月度贡献", CUTOFF)
    specs = ((money, "new_user_gmv", "returning_user_gmv", "商品 GMV（BRL）"),
             (people, "new_users", "returning_users", "有效购买用户（人）"))
    for axis, new_key, old_key, label in specs:
        style._style_axes(axis)
        new = np.array([_number(row[new_key]) for row in rows])
        old = np.array([_number(row[old_key]) for row in rows])
        for i, row in enumerate(rows):
            if row["coverage_status"] != "complete":
                axis.axvspan(i - .49, i + .49, color=NO_DATA, zorder=0)
        axis.bar(x, new, color=style.BLUE, width=.73, label="当月首次观测购买")
        axis.bar(x, old, bottom=np.where(np.isfinite(new), new, 0), color=style.TEAL,
                 width=.73, label="此前已有购买")
        axis.set_ylabel(label)
        axis.yaxis.set_major_formatter(FuncFormatter(style._format_number))
    handles, legends = money.get_legend_handles_labels()
    money.legend(handles + [Patch(facecolor=NO_DATA)], legends + ["覆盖不足"],
                 loc="upper left", bbox_to_anchor=(0, 1.23), ncols=3, frameon=False)
    _month_axis(people, months)
    people.set_xlabel("购买月份")
    _note(fig, "当月首次购买用户包含其当月的全部有效订单；历史购买用户以当月前已有有效购买识别。浅灰底为覆盖不足月份。")
    style._save(fig, path)


def _state_labels(rows):
    return sorted({(int(row["state_order"]), row["state_code"], row["state_label"])
                   for row in rows})


def _lifecycle_counts(rows, path):
    rows = _in_main(rows)
    months = sorted({row["snapshot_month"] for row in rows})
    labels = _state_labels(rows)
    counts = {(row["snapshot_month"], row["state_code"]): int(row["user_count"]) for row in rows}
    series = [[counts.get((month, code), 0) for month in months] for _, code, _ in labels]
    x = np.arange(len(months))
    fig, axis = plt.subplots(figsize=(13.6, 6.7))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.73, bottom=0.24)
    style._header(fig, "用户生命周期状态的月末变化", CUTOFF)
    style._style_axes(axis)
    axis.stackplot(x, *series, labels=[label for _, _, label in labels], colors=COLORS[:len(labels)],
                   linewidth=0.45, edgecolor="white")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=4, frameon=False, fontsize=9)
    axis.set_ylabel("用户数（人）")
    axis.set_xlabel("完整自然月月末")
    axis.yaxis.set_major_formatter(FuncFormatter(style._format_number))
    _month_axis(axis, months)
    _note(fig, "每条堆叠为该月末互斥状态的人数。图含完整月份；各月总体仅包括截至该月末已发生过购买的用户。")
    style._save(fig, path)


def _transition(states, rows, path):
    labels = _state_labels(_in_main(states))
    ids = [code for _, code, _ in labels]
    names = [label for _, _, label in labels]
    weights = {}
    pairs = Counter()
    for row in _in_main(rows):
        origin, destination = row["from_state_code"], row["to_state_code"]
        if origin in ids and destination in ids:
            key = (row["from_month"], row["to_month"], origin)
            denominator = int(row["from_users"])
            if weights.setdefault(key, denominator) != denominator:
                raise ValueError(f"Inconsistent lifecycle exposure denominator for {key}")
            pairs[origin, destination] += int(row["transition_users"])
    totals = {origin: sum(value for key, value in weights.items() if key[2] == origin) for origin in ids}
    counts = np.array([[pairs[origin, destination] for destination in ids] for origin in ids])
    rates = np.array([[100 * value / totals[origin] if totals[origin] else np.nan for value in counts[i]]
                      for i, origin in enumerate(ids)])
    fig, axis = plt.subplots(figsize=(12.6, 8.0))
    fig.subplots_adjust(left=0.20, right=0.93, top=0.80, bottom=0.25)
    style._header(fig, "生命周期状态月度迁移热力图", CUTOFF)
    image = _matrix(axis, rates, names, names, max_value=100)
    _cell_text(axis, image, rates, counts=counts, size=9, precision=1)
    axis.set_xticks(range(len(names)), names, rotation=26, ha="right", fontsize=9)
    axis.set_xlabel("迁移后的月末状态")
    axis.set_ylabel("起点月末状态")
    _colorbar(fig, axis, image, "条件迁移概率", decimals=0)
    _note(fig, "仅比较相邻完整月份有起点状态的用户。分母累加各月对的起点状态人数，格内第二行是累计迁移人次。")
    style._save(fig, path)


def _survival(rows, path):
    rows = _in_main(rows)
    names = {"cross_day": "跨日复购", "order": "订单级复购"}
    data = {key: sorted((row for row in rows if row["event_definition"] == key),
                        key=lambda row: float(row["timeline_days"])) for key in names}
    fig, (probability, risk) = plt.subplots(2, 1, figsize=(13.2, 7.4), sharex=True,
                                           gridspec_kw={"height_ratios": [2.2, 1]})
    fig.subplots_adjust(left=0.11, right=0.96, top=0.79, bottom=0.18, hspace=0.18)
    style._header(fig, "Kaplan–Meier 累计复购概率", CUTOFF)
    for axis in (probability, risk):
        style._style_axes(axis)
    small_start = []
    max_days = 0
    for (key, label), color in zip(names.items(), COLORS):
        points = data[key]
        if not points:
            raise ValueError(f"Missing KM results for {key}")
        day, cumulative, low, high, at_risk = (np.array([_number(row[field]) for row in points]) for field in
            ("timeline_days", "cumulative_probability", "lower_95", "upper_95", "at_risk"))
        max_days = max(max_days, day[-1])
        small = day[(at_risk < 1000) & np.isfinite(at_risk)]
        if len(small):
            small_start.append(small[0])
        probability.step(day, 100 * cumulative, where="post", color=color, linewidth=2, label=label)
        probability.fill_between(day, 100 * low, 100 * high, step="post", color=color, alpha=0.15)
        risk.step(day, np.where(at_risk > 0, at_risk, np.nan), where="post", color=color, linewidth=1.5)
    if small_start:
        for axis in (probability, risk):
            axis.axvspan(min(small_start), max_days, color=NO_DATA, zorder=0)
    probability.set_ylabel("累计复购概率")
    probability.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    probability.legend(loc="upper left", frameon=False, ncols=2)
    risk.set_yscale("log")
    risk.yaxis.set_major_formatter(FuncFormatter(style._format_number))
    risk.set_ylabel("风险集（人，对数）")
    risk.set_xlabel("距首次购买的时间（天）")
    risk.set_xlim(0, max_days)
    _note(fig, "色带为 95% 置信区间。灰底起点为任一曲线的风险集低于 1,000 人，尾部估计需谨慎。")
    style._save(fig, path)


def _repeat_definitions(rows, path):
    definitions = ("order", "cross_day", "cross_month")
    labels = ("订单级复购", "跨日复购", "跨月复购")
    rates = {(row["snapshot_id"], row["repeat_definition"]): row for row in rows}
    snapshots = [(MAIN_WINDOW, "主窗口"), ("confirmed_20180731", "截止日前已确认送达")]
    positions = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(11.5, 5.6))
    fig.subplots_adjust(left=0.18, right=0.90, top=0.74, bottom=0.22)
    style._header(fig, "不同复购口径的用户复购率", CUTOFF)
    style._style_axes(axis, "x")
    max_value = 0
    for (snapshot, scope), color, offset in zip(snapshots, COLORS, (-0.17, 0.17)):
        data = [rates[snapshot, key] for key in definitions]
        values = [float(row["repeat_rate_pct"]) for row in data]
        max_value = max(max_value, max(values))
        bars = axis.barh(positions + offset, values, height=.30, color=color,
                         label=f"{scope}（{int(data[0]['user_count']):,} 人）")
        axis.bar_label(bars, labels=[f"{value:.2f}% · {int(row['repeat_users']):,} 人"
                                    for row, value in zip(data, values)], padding=5, fontsize=9)
    axis.set_xlim(0, max(0.1, max_value * 1.39))
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("复购用户占比")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncols=2, frameon=False)
    _note(fig, "两组观察截止日相同，分母各自采用纳入窗口的实际客户。定义分别要求至少两笔订单、两个自然日或两个月。")
    style._save(fig, path)


def _feature_effects(rows, path):
    rows = [row for row in _in_main(rows) if row["feature_group"] == "first_order"
            and row["result_type"] in {"numeric_test", "categorical_test"} and row["effect_size"]]
    specs = (("cliffs_delta", "Cliff's δ（数值特征）", style.BLUE),
             ("cramers_v", "Cramér's V（类别特征）", style.TEAL))
    fig, axes = plt.subplots(1, 2, figsize=(14.1, 6.2))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.75, bottom=0.22, wspace=0.58)
    style._header(fig, "首购特征与 90 天跨日复购的关联效应量", CUTOFF)
    for axis, (effect, label, color) in zip(axes, specs):
        style._style_axes(axis, "x")
        items = sorted((row for row in rows if row["effect_type"] == effect),
                       key=lambda row: (-abs(float(row["effect_size"])), row["feature"]))
        if not items:
            raise ValueError(f"Missing first-order feature effects for {effect}")
        positions = np.arange(len(items))
        estimates = np.array([_number(row["effect_size"]) for row in items])
        lows = np.array([_number(row["effect_ci_low"]) for row in items])
        highs = np.array([_number(row["effect_ci_high"]) for row in items])
        axis.axvline(0, color=style.MUTED, linestyle="--", linewidth=1)
        axis.hlines(positions, lows, highs, color=color, linewidth=2)
        axis.scatter(estimates, positions, color=color, s=32, zorder=3)
        axis.set_yticks(positions, [fill(row["feature_label"], 16) for row in items], fontsize=9)
        axis.invert_yaxis()
        axis.set_xlabel(label)
        span = max((abs(x) for x in np.r_[estimates, lows, highs] if np.isfinite(x)), default=0.01) * 1.24
        axis.set_xlim((-span, span) if effect == "cliffs_delta" else (-span * .06, span))
    _note(fig, "点为效应量、线为 95% 置信区间。δ 为正表示复购组偏高；V 为无方向的关联强度。仅显示首笔订单下单时可用特征。")
    style._save(fig, path)


def _category_migration(rows, path):
    flows = [row for row in _in_main(rows) if row["analysis_mode"] == "primary"
             and row["display_eligible"] == "1" and row["transition_share_pct"]]
    origin_n = {row["origin_category_id"]: int(row["repeat_users_in_origin"]) for row in flows}
    destination_n = Counter()
    for row in flows:
        destination_n[row["destination_category_id"]] += float(row["flow_weight"])
    origins = sorted(origin_n, key=lambda key: (-origin_n[key], key))[:10]
    destinations = sorted(destination_n, key=lambda key: (-destination_n[key], key))[:10]
    if not origins or not destinations:
        raise ValueError("No category migration pathways meet the display eligibility")
    paths = {(row["origin_category_id"], row["destination_category_id"]): row for row in flows}

    def short(label):
        return fill(label.replace("_", " "), 23, break_long_words=False)

    origin_labels = {row["origin_category_id"]: short(row["origin_category_label"]) for row in flows}
    destination_labels = {row["destination_category_id"]: short(row["destination_category_label"]) for row in flows}
    rates = np.array([[_number(paths.get((a, b), {}).get("transition_share_pct")) for b in destinations]
                      for a in origins])
    counts = np.array([[_number(paths.get((a, b), {}).get("flow_weight")) for b in destinations]
                       for a in origins])
    fig, axis = plt.subplots(figsize=(15.2, 9.2))
    fig.subplots_adjust(left=0.25, right=0.94, top=0.81, bottom=0.28)
    style._header(fig, "首次至下一购买日的主要品类迁移", CUTOFF)
    image = _matrix(axis, rates, [origin_labels[a] for a in origins], [destination_labels[b] for b in destinations],
                    cmap="GnBu")
    _cell_text(axis, image, rates, counts=counts, size=8.5, precision=1)
    axis.set_xticks(range(len(destinations)), [destination_labels[b] for b in destinations],
                    rotation=36, ha="right", fontsize=9)
    axis.set_xlabel("下一购买日主要品类")
    axis.set_ylabel("首次购买日主要品类")
    _colorbar(fig, axis, image, "占该首购品类跨日复购用户比例")
    _note(fig, "分别展示人数与合格流量最大的首购、后续品类。灰色格未达展示门槛或无可展示路径；格内第二行为用户人数。")
    style._save(fig, path)


def render_figures(csv_dir: Path, figure_dir: Path) -> list[Path]:
    """Generate the ten phase-six report figures and return their paths."""
    csv_dir, figure_dir = Path(csv_dir), Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = [figure_dir / name for name in FIGURE_NAMES]

    def read(name):
        return style._read_csv(csv_dir / name)

    cohorts = read("Cohort留存率矩阵.csv")
    states = read("用户生命周期状态汇总.csv")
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
        _cohort_heatmap(cohorts, paths[0])
        _cohort_heatmap(read("Cohort累计复购率矩阵.csv"), paths[1], cumulative=True)
        _retention_curves(cohorts, paths[2])
        _monthly_contribution(read("月度新老购买用户分析.csv"), paths[3])
        _lifecycle_counts(states, paths[4])
        _transition(states, read("用户生命周期迁移矩阵.csv"), paths[5])
        _survival(read("KM复购概率曲线.csv"), paths[6])
        _repeat_definitions(read("多口径复购率对比.csv"), paths[7])
        _feature_effects(read("首购特征与复购关联分析.csv"), paths[8])
        _category_migration(read("品类复购迁移矩阵.csv"), paths[9])

    return paths
