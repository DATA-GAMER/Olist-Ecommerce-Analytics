"""Phase 10 descriptive, complaint and risk charts."""

from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

STYLE=import_module("05_user_analysis_charts")
S8=import_module("08_logistics_charts")
COLORS=[STYLE.BLUE,STYLE.TEAL,"#c27a39","#b45156","#7c69a3"]
SCOPE="严格确认送达 · 截至 2018-07-31 可获的首次有效评价"
SOURCE="Olist · ecommerce_analysis · 第十阶段订单和评价分析"


def base(title,subtitle=SCOPE,wide=False):
    fig,ax=plt.subplots(figsize=(12 if wide else 10,6))
    STYLE._header(fig,title,subtitle)
    fig.subplots_adjust(left=.13,right=.92,top=.76,bottom=.19)
    STYLE._style_axes(ax)
    return fig,ax


def save(fig,folder,name,note):
    S8.shared._note(fig,note,source=SOURCE)
    path=folder/(name+".png")
    STYLE._save(fig,path)
    return path


def percent(ax,axis="y"):
    (ax.yaxis if axis=="y" else ax.xaxis).set_major_formatter(PercentFormatter(xmax=1))


def satisfaction(outputs,folder):
    paths=[]
    score=outputs["客户评分分布"].query("analysis_scope == 'strict'")
    fig,ax=base("客户评分分布")
    vals=score.orders/score.reviewed_denominator
    ax.bar(score.review_score,vals,color=COLORS)
    ax.bar_label(ax.containers[0],labels=[f"{n:,}" for n in score.orders],padding=3,color=STYLE.NAVY)
    ax.set(xlabel="订单评分",ylabel="已评价订单比例",ylim=(0,max(vals)*1.18),xticks=list(range(1,6)))
    percent(ax)
    paths.append(save(fig,folder,"01_客户评分分布",f"分母为 {int(score.reviewed_denominator.iloc[0]):,} 笔可评价订单。"))

    monthly=outputs["月度客户满意度"].query("analysis_scope == 'strict'")
    fig,ax=base("下单月差评率与评价覆盖率",wide=True)
    x=np.arange(len(monthly))
    ax.plot(x,monthly.negative_rate,color=STYLE.BLUE,marker="o",label="差评率")
    ax.fill_between(x,monthly.negative_ci_low,monthly.negative_ci_high,color=STYLE.BLUE,alpha=.10)
    ax.plot(x,monthly.review_rate,color=STYLE.TEAL,marker=".",label="评价覆盖率")
    ax.set(xlabel="下单月份",ylabel="订单比例",ylim=(0,1.05),xticks=x[::2])
    ax.set_xticklabels(monthly.purchase_month.iloc[::2],rotation=30,ha="right")
    percent(ax)
    ax.legend(loc="center right")
    paths.append(save(fig,folder,"02_月度差评与评价覆盖", "差评分母为每月已评价订单；评价覆盖分母为每月有效订单。阴影为 Wilson 95% 区间。"))

    split=outputs["评价覆盖率及时间顺序"].query("analysis_scope == 'strict'")
    labels={"after_delivery":"签收后评价","before_delivery":"签收前评价","unknown":"未知顺序或未评价",
            "temporal_invalid":"时间逻辑异常"}
    fig,ax=base("评价记录与签收的时间顺序")
    ax.barh(split.review_time_order.map(labels),split.orders,color=COLORS[:len(split)])
    ax.bar_label(ax.containers[0],labels=[f"{n:,}" for n in split.orders],padding=4,color=STYLE.NAVY)
    ax.set(xlabel="订单数",xlim=(0,split.orders.max()*1.19))
    paths.append(save(fig,folder,"03_评价覆盖率与时序",f"总分母 {int(split.orders.sum()):,} 笔严格确认送达订单。"))

    groups=outputs["准时与逾期评分分布"]
    fig,ax=base("准时与逾期订单的评分分布")
    levels=np.arange(1,6)
    for i,(val,label) in enumerate(((0,"准时含提前"),(1,"逾期"))):
        f=groups.loc[groups.late_delivery_flag.eq(val)]
        ax.bar(levels+(i-.5)*.36,f.proportion,width=.35,color=COLORS[i],label=label+f" · n={int(f.reviewed_denominator.iloc[0]):,}")
    ax.set(xlabel="订单评分",ylabel="组内评分比例",xticks=levels)
    percent(ax)
    ax.legend()
    paths.append(save(fig,folder,"04_准时与逾期评分分布","按自然日比较实际签收与承诺送达，评分分母为对应组有效评价。"))

    bands=outputs["多维满意度指标"].query("analysis_scope == 'strict' and dimension == 'delay_band'").set_index("group_key")
    order=["提前送达","承诺当日","超期1–3天","超期4–7天","超期8–14天","超期15天及以上"]
    bands=bands.reindex([k for k in order if k in bands.index]).dropna(subset=["negative_rate"])
    fig,ax=base("配送超期等级与差评率",wide=True)
    ax.bar(np.arange(len(bands)),bands.negative_rate,color=STYLE.BLUE,alpha=.8)
    ax.errorbar(np.arange(len(bands)),bands.negative_rate,
                yerr=[(bands.negative_rate-bands.negative_ci_low).clip(0,None),
                      (bands.negative_ci_high-bands.negative_rate).clip(0,None)],fmt="none",color=STYLE.NAVY,capsize=3)
    ax.set(xlabel="自然日超期等级",ylabel="差评率",xticks=np.arange(len(bands)),ylim=(0,1))
    ax.set_xticklabels(bands.index,rotation=15)
    percent(ax)
    paths.append(save(fig,folder,"05_超期等级与差评","分母为各等级有代表评分的订单，误差线为 Wilson 95% 区间。"))
    return paths


def experience_risk(outputs,folder):
    r=outputs["客户体验风险矩阵"]
    order=outputs["客户体验改善名单"]
    f=r.loc[r.meets_sample_minimum&r.negative_rate.notna()].copy()
    fig,ax=base("客户体验风险矩阵",wide=True)
    for i,(name,b) in enumerate(f.groupby("dimension",sort=True)):
        ax.scatter(b.reviewed_orders,b.negative_rate,s=np.clip(np.sqrt(b.gmv_brl.fillna(0))*1.4,24,325),
                   alpha=.55,label=name,color=COLORS[i],edgecolors="white",linewidths=.4)
    ax.axhline(f.platform_negative_rate.median(),color=STYLE.MUTED,linestyle="--")
    ax.set(xscale="log",xlabel="有效评价量（对数）",ylabel="差评率")
    percent(ax)
    ax.legend()
    paths=[save(fig,folder,"19_客户体验经营风险矩阵","气泡大小对应商品 GMV，展示满足各自最小评价量的实体。")]
    entities=order.loc[order.dimension.isin(["route","category"])].head(12).iloc[::-1]
    if not entities.empty:
        fig,ax=base("重点品类及线路的客户体验风险",wide=True)
        positions=np.arange(len(entities))
        ax.errorbar(entities.negative_rate,positions,
                    xerr=[(entities.negative_rate-entities.negative_ci_low).clip(0,None),
                          (entities.negative_ci_high-entities.negative_rate).clip(0,None)],
                    fmt="o",capsize=3,color=STYLE.BLUE)
        ax.set(xlabel="差评率与 Wilson 95% 区间",yticks=positions)
        ax.set_yticklabels(entities.entity_key,fontsize=8)
        percent(ax,"x")
        paths.append(save(fig,folder,"11_重点品类及线路体验风险","仅展示按评价量和风险阈值筛选出的候选，标签证据用于人工复核。"))
    return paths


def ai_technical(outputs,folder):
    if "本地大模型运行记录" not in outputs:
        return []
    recorded=outputs["本地大模型运行记录"].iloc[0]
    dimensions=["JSON / 结构生成","结构合规","引文逐字匹配"]
    common=outputs["本地大模型候选预测"].text_id
    l0=outputs["L0结构化技术检查"].loc[lambda x:x.text_id.isin(common)]
    llm=[recorded.get("json_parse_rate"),recorded.get("schema_valid_rate"),recorded.get("evidence_exact_rate")]
    if any(pd.isna(x) for x in llm):
        return []
    rules=[l0.schema_valid.mean(),l0.schema_valid.mean(),l0.loc[l0.label_count.gt(0),"all_quotes_exact"].mean()]
    fig,ax=base("投诉抽取的技术输出检查",wide=True)
    y=np.arange(3)
    ax.barh(y-.18,rules,height=.34,label=f"L0 规则 · n={len(l0):,}",color=STYLE.BLUE)
    ax.barh(y+.18,llm,height=.34,label=f"Qwen 零样本 · n={int(recorded.documents):,}",color=STYLE.TEAL)
    ax.set(yticks=y,xlim=(0,1.05),xlabel="技术检查通过比例")
    ax.set_yticklabels(dimensions)
    percent(ax,"x")
    ax.legend(loc="lower right")
    return [save(fig,folder,"17_本地AI技术性能","同一批开发与验证文本。引文检查以实际提出证据为范围。人工金标准待完成。")]


def generate_figures(outputs,folder):
    with plt.rc_context({"font.family":STYLE._chinese_font(),"axes.unicode_minus":False}):
        return [*satisfaction(outputs,folder),*experience_risk(outputs,folder),*ai_technical(outputs,folder)]
