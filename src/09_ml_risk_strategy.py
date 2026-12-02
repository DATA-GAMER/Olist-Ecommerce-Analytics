"""Ranked review capacity diagnostics and historical T0 risk alerts."""

from importlib import import_module


def build_risk_strategy(predictions,orders):
    return import_module("09_ml_evaluation").build_risk_outputs(predictions,orders)
