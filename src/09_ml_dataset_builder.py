"""Separate retrospective targets from feature clocks and freeze temporal splits."""

import numpy as np
import pandas as pd

REFERENCE = pd.Timestamp("2018-08-01")
SCENARIOS = ("T0", "T1", "T2")
WINDOWS = {
    "train": ("2017-02-01", "2017-12-01", "2018-01-01"),
    "tune": ("2018-01-01", "2018-02-01", "2018-03-01"),
    "calibrate": ("2018-02-01", "2018-03-01", "2018-04-01"),
    "validation": ("2018-03-01", "2018-04-01", "2018-05-01"),
    "test": ("2018-05-01", "2018-07-01", "2018-08-01"),
}
KEYS = ["scenario","order_id"]
LABEL_FIELDS = ("late_delivery_flag","severe_delay_flag","actual_delivery_days","fulfillment_hours")


def normalize_orders(orders):
    for field in ("purchase_time","approved_time","carrier_time","delivery_time"):
        orders[field] = pd.to_datetime(orders[field])
    for field in ("item_amount","freight_amount","freight_share","weight_g","volume_cm3","distance_km","fulfillment_hours"):
        orders[field] = orders[field].astype(float)
    return orders


def build_targets(orders):
    # Final delivered membership is a retrospective adjudication. It is isolated from features.
    state = np.select(
        [
            orders.strict_member.eq(1) & orders.late_delivery_flag.notna(),
            orders.strict_member.eq(1),
            orders.delivery_time.notna(),
            orders.delivery_time_quality.eq(2),
            orders.main_member.eq(1) & orders.signed_after_reference.eq(1),
            orders.retrospective_status.eq("canceled"),
            orders.retrospective_status.eq("unavailable"),
            orders.main_member.eq(1),
        ],
        [
            "observed","invalid_promise_or_time","signoff_final_status_conflict","invalid_delivery_timestamp",
            "right_censored_delivery_after_reference","retrospective_canceled","retrospective_unavailable",
            "final_delivered_missing_signature",
        ],
        default="right_censored_or_unknown_status",
    )
    targets = orders[["order_id","strict_member","main_member",*LABEL_FIELDS]].copy()
    targets["label_state"] = state
    observed = targets.label_state.eq("observed")
    targets["label_observed_at"] = orders.delivery_time.where(observed)
    for field in LABEL_FIELDS:
        targets[field] = targets[field].where(observed)
    return targets


def prediction_clock(orders, scenario):
    purchase, approval, carrier, delivery = (orders[col] for col in
        ("purchase_time","approved_time","carrier_time","delivery_time"))
    approved = approval.ge(purchase)
    carrier_after_approved = carrier.ge(approval) & approved
    if scenario == "T0":
        proposed = purchase
        timing_reason = np.full(len(orders), "",dtype=object)
    elif scenario == "T1":
        proposed = approval.where(approved)
        timing_reason = np.select([approval.isna(), ~approved], ["approval_not_observed", "approval_before_purchase"],default="")
    else:
        proposed = carrier.where(carrier_after_approved)
        timing_reason = np.select(
            [approval.isna(),~approved,carrier.isna(),~carrier_after_approved],
            ["approval_not_observed","approval_before_purchase","handoff_not_observed","handoff_before_approval"],default=""
        )
    timing_reason = timing_reason.astype(object)
    already_arrived = proposed.notna() & delivery.le(proposed)
    timing_reason[already_arrived] = "signature_already_observed_by_prediction"
    return proposed.where(~already_arrived), timing_reason


def build_manifest(orders, targets):
    label_state = targets.label_state
    results = []
    for scenario in SCENARIOS:
        clock, timing_reason = prediction_clock(orders, scenario)
        frame = pd.DataFrame({"scenario":scenario,"order_id":orders.order_id,"prediction_time":clock})
        frame["split"] = np.select(
            [clock.isna(),clock.lt(pd.Timestamp("2017-02-01")),clock.ge(pd.Timestamp("2018-07-01"))],
            ["no_clock","early","july_holdout"],default="gap"
        )
        frame["label_cutoff"] = pd.NaT
        for split,(start,end,freeze) in WINDOWS.items():
            selected = clock.ge(pd.Timestamp(start)) & clock.lt(pd.Timestamp(end))
            frame.loc[selected,"split"] = split
            frame.loc[selected,"label_cutoff"] = pd.Timestamp(freeze)
        late_label = targets.label_observed_at.ge(frame.label_cutoff)
        frame["clock_available"] = clock.notna()
        frame["exclusion_reason"] = np.select(
            [~frame.clock_available,frame.label_cutoff.isna(),label_state.ne("observed"),late_label],
            [timing_reason,"outside_model_windows",label_state,"label_after_split_freeze"],default="included"
        )
        frame["included"] = frame.exclusion_reason.eq("included")
        results.append(frame)
    return pd.concat(results,ignore_index=True)


def summarize_manifest(manifest,targets,orders):
    sample = manifest.merge(targets[["order_id","label_state","late_delivery_flag","severe_delay_flag","label_observed_at"]],
                            on="order_id",validate="many_to_one")
    results = sample.groupby(["scenario","split"],sort=True).agg(
        candidate_rows=("order_id","size"),usable_clocks=("clock_available","sum"),included_rows=("included","sum")
    ).reset_index()
    labels = sample.loc[sample.included].groupby(["scenario","split"]).agg(
        late_orders=("late_delivery_flag","sum"),severe_orders=("severe_delay_flag","sum"),
        first_prediction=("prediction_time","min"),last_prediction=("prediction_time","max"),
        latest_label_observed=("label_observed_at","max"),label_cutoff=("label_cutoff","min")
    ).reset_index()
    results = results.merge(labels,on=["scenario","split"],how="left",validate="one_to_one")
    results["included_share"] = results.included_rows / results.candidate_rows
    results["late_rate"] = results.late_orders / results.included_rows.replace(0,np.nan)
    reasons = sample.groupby(["scenario","split","exclusion_reason"],sort=True).size().rename("orders").reset_index()
    states = (orders[["order_id","purchase_month","status_as_of"]]
              .merge(targets[["order_id","label_state","main_member","strict_member"]],on="order_id",validate="one_to_one")
              .groupby(["purchase_month","status_as_of","label_state"],sort=True).size().rename("orders").reset_index())
    boundaries = pd.DataFrame([{"split":key,"prediction_start_inclusive":vals[0],
                                "prediction_end_exclusive":vals[1],"label_cutoff_exclusive":vals[2]}
                               for key,vals in WINDOWS.items()])
    return {"样本时间切分汇总":results,"样本排除及右删失汇总":reasons,
            "月份终局观察覆盖":states,"样本时序冻结规则":boundaries}
