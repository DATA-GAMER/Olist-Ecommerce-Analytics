import json
from importlib import import_module
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
economics = import_module("12_strategy_economics")
experiments = import_module("12_strategy_experiments")
publisher = import_module("publish_business_strategy")


class EconomicsTests(unittest.TestCase):
    def test_break_even_and_zero_roi_denominator(self):
        case = economics.unit_economics(100, .014, .008888888888888889, 150, .15, .20)
        self.assertAlmostEqual(case["expected_net_benefit"], 0)
        self.assertAlmostEqual(case["break_even_delta_pp"], .888888888888889)
        self.assertTrue(pd.isna(economics.unit_economics(0, .014, 0, 150, .15, .20)["roi"]))

    def test_negative_effect_keeps_positive_expense(self):
        case = economics.unit_economics(100, .014, -.005, 150, .15, .20, k=5)
        self.assertLess(case["expected_net_benefit"], -20)
        with self.assertRaises(ValueError):
            economics.unit_economics(100, .014, -.2, 150, .15, .20)

    def test_cluster_design_effect(self):
        self.assertAlmostEqual(experiments.design_effect(15, .02), 1.28)
        self.assertGreater(experiments.design_effect(15, .02, .5), 1.28)


class PublicationTests(unittest.TestCase):
    def test_ten_schemas_and_operation_owned_rename(self):
        self.assertEqual(set(publisher.definitions()), set(publisher.OFFICIAL))
        stages, previous, forward, rollback = publisher.names_for("20261126_123456_000001", True)
        self.assertEqual(len(stages), 10)
        self.assertEqual(len(previous), 10)
        self.assertEqual(set(map(tuple, forward)), {(new, old) for old, new in rollback})
        self.assertTrue(all(name.startswith("_s12_") for name in [*stages.values(), *previous.values()]))

    def test_projection_protects_evidence_and_duplicate_keys(self):
        version = "s12_test"
        row = ("a" * 64, version, "SIMULATED_NOT_OBSERVED", "SCENARIO_ONLY", 0, None, None, None,
               "A", None, None, None, None, None, None, "test", json.dumps({"p": .1}))
        scan = publisher.Scan("simulation", version)
        scan.add(row)
        self.assertEqual(scan.result()["rows"], 1)
        with self.assertRaises(publisher.ERROR):
            scan.add(row)
        with self.assertRaises(publisher.ERROR):
            publisher.validate_row((*row[:2], "OBSERVED", *row[3:]), "simulation", version)
        with self.assertRaises(publisher.ERROR):
            publisher.validate_row((*row[:4], 1, *row[5:]), "simulation", version)

    def test_payload_precision_matches_float_csv_roundtrip(self):
        self.assertEqual(publisher.compact({"score": 120.80000000000001}), publisher.compact({"score": 120.8}))
        self.assertNotEqual(publisher.compact({"score": 120.80001}), publisher.compact({"score": 120.8}))


if __name__ == "__main__":
    unittest.main()
