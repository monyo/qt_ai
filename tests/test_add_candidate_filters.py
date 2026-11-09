import unittest

from src.premarket import generate_actions


def _ranks(*symbols):
    return [{"symbol": s, "momentum": 50.0 - i, "rank": i + 1, "rsi": 50} for i, s in enumerate(symbols)]


class AddCandidateFilterTests(unittest.TestCase):
    def _run(self, **kwargs):
        portfolio = {"cash": 10000, "positions": {}}
        symbols = ("LITE", "MU", "AAA", "BBB", "CCC", "DDD", "EEE")
        return generate_actions(
            portfolio,
            {s: 100.0 for s in symbols},
            momentum_ranks=_ranks(*symbols),
            alpha_1y_map={s: 10.0 for s in symbols},
            alpha_3y_map={s: 10.0 for s in symbols},
            **kwargs,
        )

    def test_winner_cycle_watch_symbols_not_recommended_as_momentum_add(self):
        actions = self._run(blocked_buy_symbols={"LITE", "MU"})

        add_syms = {a["symbol"] for a in actions if a["action"] == "ADD"}
        self.assertNotIn("LITE", add_syms)
        self.assertNotIn("MU", add_syms)
        self.assertIn("AAA", add_syms)

    def test_add_candidate_trend_state_uses_computed_map(self):
        actions = self._run(trend_state_map={"LITE": {"bounce_pct": 1.0, "from_high_pct": -45.0, "state": "轉弱"}})

        lite = next(a for a in actions if a["action"] == "ADD" and a["symbol"] == "LITE")
        self.assertEqual(lite["trend_state"], "轉弱")
        self.assertIn("倒V警告", lite["reason"])


if __name__ == "__main__":
    unittest.main()
