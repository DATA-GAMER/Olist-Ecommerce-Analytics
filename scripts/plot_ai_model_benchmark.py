"""Plot measured model resource use and latency by tested context window."""

import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from scripts.check_ai_environment import ARTIFACTS, ROOT


def main():
    measurements = {}
    for file in sorted(ARTIFACTS.glob("model_benchmark*.json")):
        bundle = json.loads(file.read_text(encoding="utf8"))
        for name, record in bundle["measurements"].items():
            if record["runs"]:
                measurements[name] = record["runs"]
    profiles = {}
    for name, rows in measurements.items():
        group = {}
        for row in rows:
            if row["probe"]=="context_resources":
                group.setdefault(row["context_tokens"],[]).append(row)
        if group:
            profiles[name] = sorted(group.items())
    if not profiles:
        raise RuntimeError("Actual local benchmark rows required")
    hardware = json.loads((ARTIFACTS/"environment.json").read_text(encoding="utf8"))
    physical_memory = next((row["total_mib"] for row in hardware["nvidia_gpu"]),None)
    fig,axes = plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    colors = ("#16877f","#b55a36","#436893")
    for (name,cells), color in zip(profiles.items(),colors):
        context = [size for size,_ in cells]
        for axis,key in zip(axes,("time_to_first_token_seconds","tokens_per_second","peak_gpu_allocated_mib")):
            centers = [median([probe[key] for probe in rows]) for _,rows in cells]
            axis.plot(context,centers,"o-",label=name,color=color,linewidth=2)
    for axis,title,ylabel in zip(axes,("First generated token","Generation throughput","Peak allocator footprint"),
            ("Median latency (seconds)","Median output tokens / second","Median peak allocated (MiB)")):
        axis.set(title=title,xlabel="Configured context (tokens)",ylabel=ylabel,xticks=[2048,4096,8192])
        axis.grid(axis="y",alpha=.25)
        axis.legend(fontsize=8)
        axis.spines[["right","top"]].set_visible(False)
    axes[0].set_yscale("log")
    if physical_memory:
        axes[2].axhline(physical_memory,linestyle="--",color="#687683",label="Physical GPU VRAM")
        axes[2].legend(fontsize=8)
    fig.suptitle("Olist Phase 14 · Measured local model context benchmark",fontsize=15,fontweight="bold")
    target = ROOT/"reports/figures/intelligent_analytics/model_runtime_tradeoff.png"
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=180,bbox_inches="tight")
    print(Path(target).relative_to(ROOT))


if __name__ == "__main__":
    main()
