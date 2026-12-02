"""Stage-nine locked-test charts and business decision diagnostics."""

from importlib import import_module
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

style=import_module("05_user_analysis_charts")
report_style=import_module("06_retention_charts")
plt=style.plt
SCENARIOS=("T0","T1","T2")
COLORS=(style.BLUE,style.TEAL,style.AMBER)
SOURCE="数据来源：Olist / ecommerce_analysis · 锁定测试窗口 2018 年 5–6 月"
AUDIT="阶段八严格已确认送达 · 只评价标签已知的实际订单"


def _axis(axis,title,xlabel,ylabel):
    style._style_axes(axis)
    axis.set_title(title,color=style.NAVY,fontsize=12,loc="left",pad=10)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)


def _start(title,subtitle=AUDIT,wide=False):
    fig,ax=plt.subplots(figsize=(12.4 if wide else 11.5,6.8))
    fig.subplots_adjust(left=.11,right=.94,top=.79,bottom=.19)
    style._header(fig,title,subtitle)
    return fig,ax


def _save(fig,path,note):
    report_style._note(fig,note,source=SOURCE)
    style._save(fig,path)
    return path


def _plot_curve(metrics,curves,kind,path):
    roc=kind=="ROC"
    fig,ax=_start(f"锁定测试集 {kind} 曲线")
    for scenario,color in zip(SCENARIOS,COLORS):
        data=curves.loc[curves.model_variant.eq(scenario)&curves.curve.eq(kind)]
        row=metrics.loc[metrics.model_variant.eq(scenario)].iloc[0]
        value=row.roc_auc if roc else row.average_precision
        ax.plot(data.x,data.y,lw=1.8,color=color,label=f"{scenario} · {row.model_name} · {value:.3f}")
        if not roc:
            ax.axhline(row.prevalence,color=color,linestyle=":",lw=.9,alpha=.6)
    if roc:
        ax.plot([0,1],[0,1],linestyle="--",lw=1,color=style.MUTED)
    _axis(ax,"时间外测试表现","假阳性率" if roc else "召回率","真阳性率" if roc else "精确率")
    ax.set_xlim(0,1)
    ax.set_ylim(bottom=0,top=1)
    ax.legend(loc="lower right" if roc else "upper right")
    detail="对角线表示随机排序。" if roc else "同色虚线对应各样本的观察逾期率，便于比较不平衡标签下的排序表现。"
    return _save(fig,path,detail+" T0、T1、T2 具有各自的可用时点与样本。")


def _confusion(metrics,path):
    fig,axes=plt.subplots(1,3,figsize=(13,5.7))
    fig.subplots_adjust(left=.08,right=.95,top=.76,bottom=.18,wspace=.28)
    style._header(fig,"锁定测试集混淆矩阵",AUDIT)
    for ax,s in zip(axes,SCENARIOS):
        row=metrics.loc[metrics.model_variant.eq(s)].iloc[0]
        matrix=np.array([[row.tn,row.fp],[row.fn,row.tp]],dtype=float)
        row_sum=matrix.sum(axis=1,keepdims=True)
        pct=np.divide(matrix,row_sum,out=np.zeros_like(matrix),where=row_sum!=0)
        ax.imshow(pct,vmin=0,vmax=1,cmap="Blues")
        ax.set_title(f"{s} · 阈值 {row.threshold:.3f}",fontsize=11)
        ax.set_xticks([0,1],labels=["预测准时","预测逾期"])
        ax.set_yticks([0,1],labels=["实际准时","实际逾期"])
        for i,j in np.ndindex(matrix.shape):
            ax.text(j,i,f"{matrix[i,j]:,.0f}\n{pct[i,j]:.1%}",ha="center",va="center",color="white" if pct[i,j]>.6 else style.NAVY)
    return _save(fig,path,"格内显示笔数及该实际标签内的比例。阈值在独立验证窗冻结。")


def _reliability(cal,path):
    fig,ax=_start("概率校准曲线")
    largest=0.01
    for scenario,color in zip(SCENARIOS,COLORS):
        for variant,ls,alpha in (("selected_calibrated","-",1.),("selected_raw",":",.55)):
            sample=cal.loc[cal.model_variant.eq(scenario)&cal.variant.eq(variant)].sort_values("mean_probability")
            largest=max(largest,sample.mean_probability.max(),sample.observed_rate.max())
            ax.plot(sample.mean_probability,sample.observed_rate,marker="o",markersize=4,lw=1.5,
                    color=color,ls=ls,alpha=alpha,label=f"{scenario} {'校准' if ls=='-' else '原始'}")
    limit=min(1.,largest*1.06)
    ax.plot([0,limit],[0,limit],ls="--",color=style.MUTED,label="理想校准")
    _axis(ax,"等概率宽度分箱","平均预测概率","实际逾期率")
    ax.set(xlim=(0,limit),ylim=(0,limit))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=2,fontsize=9)
    return _save(fig,path,"仅显示有样本的分箱。实际样本量与逾期数见测试校准 CSV。")


def _risk(groups,path):
    fig,ax=_start("已冻结风险分层的实际逾期率")
    names=["低","中","高","极高"]
    for index,(scenario,color) in enumerate(zip(SCENARIOS,COLORS)):
        data=groups.loc[groups.model_variant.eq(scenario)].set_index("risk_tier").loc[["low","medium","high","critical"]]
        loc=np.arange(4)+(.22*(index-1))
        heights=data.late_rate.to_numpy(dtype=float)
        intervals=np.array([heights-data.late_ci_low.to_numpy(),data.late_ci_high.to_numpy()-heights])
        yerr=np.clip(intervals,0,None)
        ax.errorbar(loc,heights,yerr=yerr,fmt="o",ms=6,capsize=3,color=color,label=scenario)
        for xx,yy,nn in zip(loc,heights,data.n):
            if np.isfinite(yy):
                ax.text(xx,yy,f"n={nn:,}",fontsize=7,rotation=50,ha="left",va="bottom",color=color)
    _axis(ax,"各层观察逾期率与 Wilson 95% 区间","验证期冻结的风险层级","实际逾期率")
    ax.set_xticks(range(4),labels=names)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    return _save(fig,path,"分母为同一风险层已成熟且可评价的订单。概率阈值相同处允许出现空层。")


def _budget(data,path,lift=False):
    fig,ax=_start("人工复核预算与累计提升" if lift else "人工复核预算与累计逾期捕获")
    for scenario,color in zip(SCENARIOS,COLORS):
        sample=data.loc[data.model_variant.eq(scenario)].sort_values("actual_budget_fraction")
        ax.plot(sample.actual_budget_fraction,sample["lift" if lift else "capture_recall"],color=color,lw=2,label=scenario)
    if lift:
        ax.axhline(1,linestyle="--",color=style.MUTED,label="随机筛选")
    else:
        ax.plot([0,1],[0,1],linestyle="--",color=style.MUTED,label="随机筛选")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    _axis(ax,"按冻结概率由高至低分配复核","复核订单占比","累计提升（倍）" if lift else "逾期订单累计召回")
    ax.set_xlim(0,1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    return _save(fig,path,"同分按订单 ID 固定顺序。仅对可评价订单计算，实际队列还包含结局未知的订单。")


def _threshold(data,path):
    fig,ax=_start("T0 决策阈值敏感性")
    sample=data.loc[data.model_variant.eq("T0")].sort_values("threshold")
    chosen=float(sample.loc[sample.frozen_selected.eq(1),"threshold"].iloc[0])
    for key,text,color in (("precision","精确率",style.BLUE),("recall","召回率",style.TEAL),("f1","F1",style.AMBER)):
        ax.plot(sample.threshold,sample[key],marker="o",markersize=4,lw=1.7,color=color,label=text)
    ax.axvline(chosen,linestyle="--",color=style.MUTED,label=f"验证期阈值 {chosen:.3f}")
    _axis(ax,"锁定测试集在固定示范阈值网格上的变化","预测逾期阈值","指标值")
    ax.legend()
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    return _save(fig,path,"本图用于检视灵敏度，模型及正式风险阈值均在测试之前选定。")


def _importance(data,path,permutation=False):
    if data.empty:
        return None
    sample=data.loc[data.model_variant.eq("T0")].nlargest(12,"importance").sort_values("importance")
    fig,ax=_start("T0 置换重要性" if permutation else "T0 分字段 SHAP 全局重要性",wide=True)
    fig.subplots_adjust(left=.28)
    axis="置换后平均 AP 降低" if permutation else "平均绝对 SHAP 贡献"
    values=sample.importance.to_numpy()
    labels=sample.feature.str.replace("_"," ",regex=False)
    colors=[style.BLUE if val>=0 else style.TEAL for val in values]
    err=sample.importance_sd.to_numpy() if permutation else None
    ax.barh(labels,values,color=colors,xerr=err,alpha=.85)
    _axis(ax,"排名前 12 的原始输入字段",axis,"")
    ax.tick_params(axis="y",labelsize=8)
    note="误差线表示重复置换差值的标准差，负值可由噪声与特征依赖产生。" if permutation else "同一原始字段的编码项先按订单加总，再对绝对贡献求均值。"
    return _save(fig,path,note)


def generate_figures(outputs,predictions,folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    all_metrics=outputs["锁定测试集模型指标"]
    metrics=all_metrics.loc[all_metrics.variant.eq("selected_calibrated")&all_metrics.split.eq("test")]
    curves=outputs["测试判别曲线"]
    gains=outputs["模型累计增益与提升"]
    with plt.rc_context({"font.family":[style._chinese_font(),"DejaVu Sans"],
                         "font.size":10,"axes.unicode_minus":False}):
        paths=[
            _plot_curve(metrics,curves,"ROC",folder/"01_ROC曲线.png"),
            _plot_curve(metrics,curves,"PR",folder/"02_PR曲线.png"),
            _confusion(metrics,folder/"03_混淆矩阵.png"),
            _reliability(outputs["测试校准曲线"],folder/"04_概率校准曲线.png"),
            _risk(outputs["风险层级与命中表现"],folder/"05_风险分层.png"),
            _budget(gains,folder/"06_Lift提升曲线.png",lift=True),
            _budget(gains,folder/"07_Gains累计增益.png"),
            _threshold(outputs["风险阈值敏感性"],folder/"08_阈值敏感性.png"),
            _importance(outputs["SHAP全局重要性"],folder/"12_SHAP全局重要性.png"),
            _importance(outputs["置换重要性"],folder/"13_置换重要性.png",permutation=True),
        ]
    return sorted([p for p in paths if p is not None]+list(folder.glob("09_SHAP*"))+
                  list(folder.glob("10_SHAP*"))+list(folder.glob("11_SHAP*")))
