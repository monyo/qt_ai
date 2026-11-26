import unittest
from datetime import date

from src.ai_capex import (_contiguous, _validate_research, evaluate_signals, pick_value_candidates,
                          portfolio_exposure, reverse_dcf)


class ReverseDcfTests(unittest.TestCase):
    def test_zero_growth_value_round_trips(self):
        # g=0 時 EV = FCF × 年金現值 + 終值現值；反推應得到 ~0%
        fcf, r, tg = 100.0, 0.09, 0.03
        ev = sum(fcf / (1 + r) ** t for t in range(1, 11)) + fcf * (1 + tg) / (r - tg) / (1 + r) ** 10
        self.assertAlmostEqual(reverse_dcf(ev, fcf), 0.0, places=3)

    def test_non_positive_fcf_has_no_solution(self):
        self.assertIsNone(reverse_dcf(1000, -5))
        self.assertIsNone(reverse_dcf(1000, 0))


class DataQualityTests(unittest.TestCase):
    def test_missing_quarter_is_not_contiguous(self):
        full = [date(2026, 9, 30), date(2026, 6, 30), date(2026, 3, 31)]
        gap = [date(2026, 9, 30), date(2026, 3, 31), date(2025, 12, 31)]
        self.assertTrue(_contiguous(full))
        self.assertFalse(_contiguous(gap))

    def test_reported_data_point_requires_source(self):
        bad = {"trend": "stable", "data_points": [
            {"metric": "x", "kind": "reported", "confidence": "high", "source": "", "published_at": "2026-11-01"}]}
        self.assertIn("source", _validate_research(bad))
        bad_kind = {"trend": "stable", "data_points": [
            {"metric": "x", "kind": "fact", "confidence": "high", "source": "u", "published_at": "d"}]}
        self.assertIsNotNone(_validate_research(bad_kind))


class SignalTests(unittest.TestCase):
    AGG = {"capex_yoy": 100, "ocf_yoy": 20, "fcf_yoy": 5, "da_yoy": 10, "revenue_yoy": 20}

    def test_first_quarter_capex_flag_does_not_count_until_consecutive(self):
        flags, level = evaluate_signals(self.AGG, [], {}, previous=None)
        self.assertEqual([f["rule"] for f in flags], ["capex_outpaces_ocf"])
        self.assertTrue(level.startswith("🟢"))

        _, level = evaluate_signals(self.AGG, [], {}, previous={"capex_outpaces_ocf": True})
        self.assertTrue(level.startswith("🟡"))

    def test_two_confirmed_flags_trigger_reweight(self):
        agg = {**self.AGG, "fcf_yoy": -30}
        research = {"compute": {"gpu_price_change_qoq_pct": -20}}
        _, level = evaluate_signals(agg, [], research)
        self.assertTrue(level.startswith("🔴"))


class AiTierTests(unittest.TestCase):
    def test_value_picks_cap_ai_and_backfill_with_non_ai(self):
        ranked = [{"symbol": s} for s in ("MU", "WDC", "NVDA", "STX", "DASH", "EXPE", "DVA")]
        picks = [c["symbol"] for c in pick_value_candidates(ranked, 4, 2)]
        self.assertEqual(picks, ["MU", "WDC", "DASH", "EXPE"])
        self.assertEqual([c["symbol"] for c in pick_value_candidates(ranked, 2, 0)], ["DASH", "EXPE"])

    def test_exposure_counts_capex_tiers_separately_from_ai_apps(self):
        portfolio = {"cash": 0, "positions": {"GOOG": {"shares": 1}, "VOO": {"shares": 1}},
                     "value_positions": {"APP": {"shares": 1}}}
        exp = portfolio_exposure(portfolio, {"GOOG": 30, "VOO": 50, "APP": 20})
        self.assertAlmostEqual(exp["capex_weight"], 30)
        self.assertAlmostEqual(exp["app_weight"], 20)


if __name__ == "__main__":
    unittest.main()
