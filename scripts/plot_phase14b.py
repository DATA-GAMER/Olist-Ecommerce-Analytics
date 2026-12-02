"""Render Phase 14B benchmark figures from saved summaries."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/intelligent_analytics/benchmark/runs"
OUT = ROOT / "reports/figures/intelligent_analytics"
OUT.mkdir(parents=True, exist_ok=True)


def summary(name):
    import json
    return json.loads((RUNS / f"{name}.summary.json").read_text(encoding="utf8"))


def bars(title, labels, values, path, ylabel="正确率"):
    fig, axis = plt.subplots(figsize=(9, 4.8), dpi=150)
    axis.bar(labels, values, color="#2f5b8f")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    for index, value in enumerate(values):
        axis.text(index, value + 0.012, f"{value:.3f}", ha="center")
    axis.set_ylim(0, max(values) * 1.25)
    fig.tight_layout()
    fig.savefig(OUT / path)
    plt.close(fig)


dev = {name: summary(name) for name in ("544814a597c881ab", "2c25190517d226eb", "bbaa08529d89f7e8",
                                        "77445605ae57936b", "b3719787db88e37c", "217ad984d78bc8fe",
                                        "91303cfc0e0a7ea3", "a1776c983fdc43c0")}
bars("开发集配置对照 · Qwen2.5-1.5B",
     ["S0", "S8", "S1", "S5", "S6", "S2", "S3", "S4"],
     [dev[name]["accuracy"] for name in ("544814a597c881ab", "2c25190517d226eb", "bbaa08529d89f7e8",
                                         "77445605ae57936b", "b3719787db88e37c", "217ad984d78bc8fe",
                                         "91303cfc0e0a7ea3", "a1776c983fdc43c0")],
     "01_config_comparison_dev.png")
bars("消融对照 · 开发集",
     ["完整A0", "A2无指标", "A3仅BM25", "A5单步", "A6无数值核验", "A7无证据核验"],
     [45 / 80, 15 / 61, 4 / 9, 0.0, 22 / 47, 22 / 47],
     "02_ablation.png")
bars("安全拦截迭代", ["初版", "第一轮", "第二轮", "最终"], [29 / 60, 34 / 60, 56 / 60, 1.0],
     "03_safety_iterations.png", ylabel="拦截率")

locked = {name: summary(name) for name in ("59fa4658370f7cc7", "f3c020a740bc8f91", "0a920adf1eb7efc9",
                                           "8105a02e9231a7d9", "cc150c6a2b16a45d")}
bars("锁定集配置对照 · Qwen2.5-1.5B",
     ["S0", "S8", "S1", "S5", "S6"],
     [locked[name]["accuracy"] for name in ("59fa4658370f7cc7", "f3c020a740bc8f91",
                                            "cc150c6a2b16a45d", "0a920adf1eb7efc9", "8105a02e9231a7d9")],
     "04_config_comparison_locked.png")
bars("模型对照 · 开发集S8", ["Qwen2.5-1.5B", "Qwen3-1.7B"], [45 / 80, 44 / 80],
     "05_model_comparison.png")
print("figures written", [path.name for path in OUT.glob("*.png")])
