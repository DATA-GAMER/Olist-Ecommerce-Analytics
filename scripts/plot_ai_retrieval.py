"""Render checked Phase 14 retrieval metrics as static research figures."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.intelligent_analytics.retrieval_eval import OUT

OUTPUT=Path("reports/figures/intelligent_analytics")
COLORS=["#096969","#415E9A","#D26B2A","#705C99"]


def rows(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    results=rows("rag_retrieval_summary.csv")
    selected=[row for row in results if row["split_strategy"]=="structure"]
    methods=list(dict.fromkeys(row["method"] for row in selected))
    figure,axes=plt.subplots(1,2,figsize=(9,4))
    for method,color in zip(methods,COLORS):
        series=[row for row in selected if row["method"]==method]
        for axis,key,label in zip(axes,["recall","ndcg"],["Passage Recall","nDCG"]):
            axis.plot([int(row["k"]) for row in series],[float(row[key]) for row in series],"o-",label=method.upper(),color=color)
            axis.set(xlabel="Top-k retrieved passages",ylabel=label,ylim=(0,1),xticks=[1,3,5])
            axis.grid(axis="y",alpha=.2)
    figure.suptitle("Phase 14 evidence retrieval · 16 source-anchored questions")
    axes[1].legend(loc="upper left",frameon=False)
    figure.tight_layout()
    figure.savefig(OUTPUT/"retrieval_recall_ndcg.png",dpi=170)
    plt.close(figure)

    source=rows("schema_linking_cases.csv")
    if not all(row["prompt_tokens_bge"] for row in source):
        return
    methods=list(dict.fromkeys(row["mode"] for row in source))
    figure,axis=plt.subplots(figsize=(7,4))
    for method,color in zip(methods,COLORS):
        group=[row for row in source if row["mode"]==method]
        x=mean(int(row["prompt_tokens_bge"]) for row in group)
        y=mean(float(row["recall"]) for row in group)
        axis.scatter(x,y,color=color,label=method.upper(),s=65)
        offsets={"full":(-28,7),"keyword":(8,-12),"dense":(6,7),"hybrid":(8,7)}
        axis.annotate(method.upper(),(x,y),xytext=offsets[method],textcoords="offset points")
    axis.set(xscale="log",xlabel="Mean candidate schema tokens (BGE-M3 tokenizer)",ylabel="Mean table recall",ylim=(0,1.12))
    axis.grid(alpha=.2)
    figure.suptitle("Schema candidate scope and recall · 6 scoped cases")
    figure.tight_layout()
    figure.savefig(OUTPUT/"schema_linking_scope.png",dpi=170)
    plt.close(figure)


if __name__=="__main__":
    main()
