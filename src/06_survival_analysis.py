"""Kaplan–Meier estimates and frozen-rule RFM sensitivity for Olist phase 06."""

from collections import Counter
from pathlib import Path
import csv
import math

from lifelines import KaplanMeierFitter
import numpy as np
import pandas as pd


HORIZONS = (7, 14, 30, 60, 90, 180)
LOW_RISK_SET = 100


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def estimate_survival(csv_dir: Path):
    """Fit daily curves and check the independently accumulated product limit."""
    source = pd.read_csv(csv_dir / "生存分析事件与删失数据.csv", encoding="utf-8-sig")
    if source.duplicated(["snapshot_id", "event_definition", "customer_unique_id"]).any():
        raise ValueError("Duplicate survival subjects within a snapshot and event definition")
    expected = {
        (row["snapshot_id"], row["repeat_definition"]): (int(row["user_count"]), int(row["repeat_users"]))
        for row in read_rows(csv_dir / "多口径复购率对比.csv")
        if row["repeat_definition"] in ("order", "cross_day")
    }
    fitted_keys = set()
    probability_frames = []
    summaries = []
    for (snapshot, definition), rows in source.groupby(["snapshot_id", "event_definition"], sort=True):
        durations = rows["duration_days"].to_numpy(dtype=int)
        observed = rows["event_observed"].to_numpy(dtype=int)
        followup = rows["observation_days"].to_numpy(dtype=int)
        start = pd.to_datetime(rows["first_purchase_date"])
        event_date = pd.to_datetime(rows["event_date"])
        cutoff = pd.to_datetime(rows["cutoff_date"])
        event_gap = (event_date - start).dt.days
        n = len(durations)
        event_count = int(observed.sum())
        if (
            (n, event_count) != expected[(snapshot, definition)]
            or not np.isin(observed, [0, 1]).all()
            or not np.array_equal(event_date.notna().to_numpy(), observed == 1)
            or not np.array_equal((cutoff - start).dt.days.to_numpy(), followup)
            or not np.array_equal(event_gap[observed == 1].to_numpy(), durations[observed == 1])
            or (durations < 0).any()
            or (durations > followup).any()
            or (durations[observed == 0] != followup[observed == 0]).any()
            or (definition == "cross_day" and (durations[observed == 1] == 0).any())
        ):
            raise ValueError(f"Survival timing or count reconciliation failed: {snapshot}/{definition}")

        timeline = np.arange(durations.max() + 1)
        if timeline[-1] < max(HORIZONS):
            raise ValueError("Survival follow-up does not cover requested landmarks")
        km = KaplanMeierFitter(alpha=0.05)
        km.fit(durations, observed, timeline=timeline, ci_labels=["survival_lower", "survival_upper"])
        survival = km.survival_function_.iloc[:, 0].to_numpy()
        ci = km.confidence_interval_survival_function_
        removed = np.bincount(durations, minlength=timeline.size)
        events = np.bincount(durations[observed == 1], minlength=timeline.size)
        censored = removed - events
        at_risk = np.cumsum(removed[::-1])[::-1]
        independent = np.cumprod(1.0 - events / at_risk)
        if (
            not np.allclose(independent, survival, rtol=0, atol=1e-10)
            or not np.array_equal(removed, events + censored)
            or int(events.sum() + censored.sum()) != n
            or (np.diff(survival) > 1e-10).any()
        ):
            raise ValueError(f"Kaplan–Meier independently calculated risk sets disagree: {snapshot}/{definition}")

        probability_frames.append(pd.DataFrame({
            "snapshot_id": snapshot, "event_definition": definition, "timeline_days": timeline,
            "survival": survival, "cumulative_probability": 1.0 - survival,
            "lower_95": 1.0 - ci["survival_upper"].to_numpy(),
            "upper_95": 1.0 - ci["survival_lower"].to_numpy(),
            "at_risk": at_risk, "events": events, "censored": censored,
            "cum_events": np.cumsum(events), "cum_censored": np.cumsum(censored),
            "small_risk_set": (at_risk < LOW_RISK_SET).astype(int),
        }))
        population_median = km.median_survival_time_
        stable_days = timeline[at_risk >= LOW_RISK_SET]
        summaries.append((
            snapshot, definition, n, event_count, n - event_count, int(events[0]),
            float(np.median(durations[observed == 1])) if event_count else None,
            int(population_median) if math.isfinite(population_median) else None,
            "reached" if math.isfinite(population_median) else "not_reached",
            int(timeline[-1]), int(at_risk[-1]), int(stable_days[-1]) if stable_days.size else None,
            LOW_RISK_SET,
        ))
        fitted_keys.add((snapshot, definition))
    if fitted_keys != set(expected):
        raise ValueError("Missing one or more expected survival samples")
    probabilities = pd.concat(probability_frames, ignore_index=True)
    probabilities.to_csv(csv_dir / "KM复购概率曲线.csv", encoding="utf-8-sig", index=False, float_format="%.9f")
    probabilities.loc[probabilities.timeline_days.isin(HORIZONS)].to_csv(
        csv_dir / "KM累计复购概率.csv", encoding="utf-8-sig", index=False, float_format="%.9f"
    )
    write_rows(csv_dir / "KM样本与中位时间.csv", (
        "snapshot_id", "event_definition", "user_count", "events", "censored", "events_day_0",
        "median_observed_repeat_days", "km_median_days", "median_status", "last_observed_days",
        "last_observed_at_risk", "last_day_risk_at_least_threshold", "low_risk_threshold",
    ), summaries)
    return summaries


def frozen_segment(recency_score, frequency, monetary_score):
    """Phase 05 rules in their published first-match order."""
    if frequency >= 2:
        if recency_score >= 3 and monetary_score is not None and monetary_score >= 4:
            return "high_value_repeat"
        if recency_score >= 2:
            return "high_potential_repeat"
        return "at_risk_repeat"
    if monetary_score == 5:
        return "high_spend_single"
    if recency_score >= 4:
        return "recent_single"
    if recency_score == 1:
        return "long_inactive_single"
    if recency_score >= 2 and monetary_score is not None and monetary_score >= 3:
        return "active_regular"
    return "ordinary_low_value"


def export_rfm_sensitivity(csv_dir: Path, phase05_dir: Path):
    """Hold R and M fixed, replace F with orders, days or months, and crosswalk tiers."""
    snapshot = {
        row["customer_unique_id"]: row
        for row in read_rows(csv_dir / "用户复购口径明细.csv") if row["snapshot_id"] == "main_20180731"
    }
    labels = {row["segment_code"]: row["segment_label"]
              for row in read_rows(phase05_dir / "RFM用户分层规则.csv")}
    variant_fields = {"order": "order_count", "cross_day": "distinct_days", "cross_month": "distinct_months"}
    users = set()
    transitions = Counter()
    for row in read_rows(phase05_dir / "RFM用户评分明细.csv"):
        user = row["customer_unique_id"]
        if user in users or user not in snapshot:
            raise ValueError("Phase 05 RFM IDs do not reconcile to phase 06 main window")
        users.add(user)
        repeat = snapshot[user]
        recency_score = int(row["r_score"])
        monetary_score = int(row["m_score"]) if row["m_score"] else None
        old_segment = row["segment_code"]
        if int(repeat["order_count"]) != int(row["order_count"]):
            raise ValueError("Phase 05 and phase 06 order frequency differ")
        for definition, field in variant_fields.items():
            new_segment = frozen_segment(recency_score, min(int(repeat[field]), 5), monetary_score)
            if definition == "order" and new_segment != old_segment:
                raise ValueError("Frozen phase 05 logic failed to reproduce a published segment")
            transitions[(definition, old_segment, new_segment)] += 1
    if users != set(snapshot):
        raise ValueError("Phase 05 and phase 06 RFM populations differ")
    base_counts = Counter({origin: count for (definition, origin, _), count in transitions.items()
                           if definition == "order"})
    write_rows(csv_dir / "RFM复购口径分层迁移.csv", (
        "repeat_definition", "origin_segment", "origin_label", "new_segment", "new_label",
        "users", "origin_users", "transition_pct",
    ), (
        (definition, origin, labels[origin], destination, labels[destination], count,
         base_counts[origin], round(100 * count / base_counts[origin], 6))
        for (definition, origin, destination), count in sorted(transitions.items())
    ))
    summary = []
    for definition in variant_fields:
        count = sum(value for (variant, _, _), value in transitions.items() if variant == definition)
        same = sum(value for (variant, origin, destination), value in transitions.items()
                   if variant == definition and origin == destination)
        summary.append((definition, count, same, count - same, round(100 * (count - same) / count, 6)))
    write_rows(csv_dir / "RFM复购口径分层汇总.csv",
               ("repeat_definition", "total_users", "same_segment_users", "changed_segment_users", "changed_pct"),
               summary)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recompute chapter 06 KM CSVs from an existing event/censoring export.")
    parser.add_argument("csv_dir", type=Path)
    args = parser.parse_args()
    estimate_survival(args.csv_dir)
