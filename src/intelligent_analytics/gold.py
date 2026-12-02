"""Independent gold references and grading primitives for Phase 14B."""

from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from hashlib import sha256
import csv
import json
from pathlib import Path

from .catalog import ROOT


BEGIN = "2016-09-01"
END = "2018-07-31"
RAW = ROOT / "data/raw"


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def cents(value):
    return int(Decimal(value) * 100)


class RawReference:
    """Independent aggregation over the original CSVs."""

    def __init__(self):
        customers = {r["customer_id"]: (r["customer_unique_id"], r["customer_state"], r["customer_city"]) for r in rows("data/raw/olist_customers_dataset.csv")}
        self.orders = [(r["order_id"], r["order_purchase_timestamp"][:10], r["order_status"], *customers[r["customer_id"]])
                       for r in rows("data/raw/olist_orders_dataset.csv")]
        self.items = defaultdict(list)
        categories = {r["product_id"]: r["product_category_name"] or "__unknown__" for r in rows("data/raw/olist_products_dataset.csv")}
        for r in rows("data/raw/olist_order_items_dataset.csv"):
            self.items[r["order_id"]].append((categories[r["product_id"]], cents(r["price"]), cents(r["freight_value"]),
                                              r["product_id"], r["seller_id"]))
        self.payment = Counter()
        for r in rows("data/raw/olist_order_payments_dataset.csv"):
            self.payment[r["order_id"]] += cents(r["payment_value"])

    def scope(self, start=BEGIN, end=END, state=None, category=None, status=None, city=None):
        results = []
        for ident, day, order_status, customer, destination, destination_city in self.orders:
            if (not start <= day <= end or state and destination != state or status and order_status != status
                    or city and destination_city.casefold() != city.casefold()):
                continue
            entries = self.items.get(ident, ())
            if category:
                entries = [item for item in entries if item[0] == category]
                if not entries:
                    continue
            results.append((ident, day, order_status, customer, destination, entries))
        return results

    def metrics(self, **filters):
        filters = dict(filters)
        filters["start"] = filters.pop("start_date", BEGIN)
        filters["end"] = filters.pop("end_date", END)
        result = self.scope(**filters)
        delivered = [record for record in result if record[2] == "delivered"]
        all_items = [item for record in delivered for item in record[-1]]
        paid = [self.payment[r[0]] for r in result if r[0] in self.payment]
        by_customer = defaultdict(set)
        for _, day, _, customer, _, _ in delivered:
            by_customer[customer].add(day)
        gmv = sum(item[1] for item in all_items) / 100 if all_items else None
        known = sum(bool(record[-1]) for record in delivered)
        return {
            "gmv": gmv,
            "orders": len(result),
            "customers": len({r[3] for r in result}),
            "buying_customers": len(by_customer),
            "delivered_orders": len(delivered),
            "repurchase_rate": sum(len(days) > 1 for days in by_customer.values()) / len(by_customer) if by_customer else None,
            "aov": gmv / known if known else None,
            "gmv_per_buyer": gmv / len(by_customer) if gmv is not None and by_customer else None,
            "items": len(all_items),
            "products": len({i[3] for i in all_items}),
            "active_sellers": len({i[4] for i in all_items}),
            "freight": sum(i[2] for i in all_items) / 100 if all_items else None,
            "payment": sum(paid) / 100 if paid else None,
            "completion_rate": len(delivered) / len(result) if result else None,
            "cancellation_rate": sum(r[2] == "canceled" for r in result) / len(result) if result else None,
        }

    def monthly(self, year, month, **filters):
        start = f"{year:04d}-{month:02d}-01"
        from calendar import monthrange
        end = f"{year:04d}-{month:02d}-{monthrange(year, month)[1]:02d}"
        return self.metrics(start=start, end=end, **filters)

    def rank(self, start, end, dimension, k, value="gmv", state=None):
        totals = Counter()
        for _, _, status, _, destination, items in self.scope(start=start, end=end, state=state):
            if status != "delivered":
                continue
            for item in items:
                group = destination if dimension == "state" else item[0]
                totals[group] += item[1] if value == "gmv" else 1
        return [{dimension: group, value: amount / 100 if value == "gmv" else amount}
                for group, amount in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]

    def category_state(self, start, end, category, k=3):
        totals = Counter()
        for _, _, status, _, destination, items in self.scope(start=start, end=end, category=category):
            if status != "delivered":
                continue
            totals[destination] += sum(item[1] for item in items)
        return [{"state": state, "gmv": amount / 100} for state, amount in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]

    def state_category(self, start, end, state, k=5):
        totals = Counter()
        for _, _, status, _, destination, items in self.scope(start=start, end=end, state=state):
            if status != "delivered":
                continue
            for item in items:
                totals[item[0]] += item[1]
        return [{"category": category, "gmv": amount / 100} for category, amount in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]

    def delivered_by_status(self, start, end):
        counter = Counter()
        for _, _, status, *_ in self.scope(start=start, end=end):
            counter[status] += 1
        return dict(counter)

    def month_category_rank(self, start, end, k=5):
        totals = Counter()
        for _, _, status, _, _, items in self.scope(start=start, end=end):
            if status != "delivered":
                continue
            for item in items:
                totals[item[0]] += item[1]
        return [{"category": category, "gmv": amount / 100} for category, amount in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]

    def category_aov(self, start, end, category, k=5):
        records = Counter()
        orders = set()
        for ident, _, status, *_ in self.scope(start=start, end=end, category=category):
            if status != "delivered":
                continue
            records[category] += sum(item[1] for item in self.items.get(ident, ()) if item[0] == category)
            orders.add(ident)
        return [{"category": category, "aov": records[category] / 100 / len(orders)}] if orders else []

    def state_completion(self, start, end, k=27):
        delivered = Counter()
        total = Counter()
        for _, _, status, _, state, _ in self.scope(start=start, end=end):
            total[state] += 1
            delivered[state] += int(status == "delivered")
        return [{"state": state, "completion_rate": delivered[state] / total[state]}
                for state, amount in sorted(total.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]


def independent_power(baseline, mde, alpha=0.025, power=0.8, attrition=0.0):
    from statistics import NormalDist

    target = baseline + mde
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    per_arm = (z_alpha + z_power) ** 2 * (baseline * (1 - baseline) + target * (1 - target)) / mde ** 2
    if attrition:
        per_arm /= 1 - attrition
    return per_arm


def independent_simulation(budget, candidates, delta, aov=150.0, margin=0.15, contact=0.2, service=1.0,
                           baseline=0.0143428080529):
    unit_cost = contact + max(delta, 0.0) * service
    reach = min(candidates, int(budget / unit_cost)) if budget > 0 else 0
    contact_cost = reach * contact
    incremental_orders = reach * delta
    incremental_gmv = incremental_orders * aov
    contribution = incremental_gmv * margin
    service_cost = reach * max(delta, 0.0) * service
    net = contribution - contact_cost - service_cost
    return {"allocated_quantity": reach, "allocated_cost": round(contact_cost + service_cost, 6),
            "incremental_orders": incremental_orders, "incremental_gmv": incremental_gmv,
            "expected_net_benefit": round(net, 6), "baseline": baseline}


def digest_file(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def values_match(observed, expected, tolerance):
    if isinstance(expected, dict):
        return isinstance(observed, dict) and all(
            key in observed and values_match(observed[key], value, tolerance) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (isinstance(observed, list) and len(observed) == len(expected)
                and all(values_match(left, right, tolerance) for left, right in zip(observed, expected)))
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if observed is None:
            return False
        try:
            return abs(float(observed) - expected) <= tolerance
        except (TypeError, ValueError):
            return False
    return observed == expected


def ledger_values(answer):
    return {row.get("metric_id"): row.get("value") for row in answer.get("numeric_ledger", [])}


def citation_sources(answer):
    return [item.get("source", "") for item in answer.get("citations", [])]
