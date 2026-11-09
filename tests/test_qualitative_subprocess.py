import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from src.qualitative import (
    _build_hermes_command,
    _decode_json,
    _extract_json,
    collect_qualitative_candidates,
    generate_qualitative_data,
)


class QualitativeCommandTests(unittest.TestCase):
    def test_fundamental_screen_candidates_merge_with_momentum_candidates(self):
        candidates = collect_qualitative_candidates({
            "actions": [{"symbol": "BOTH", "rsi": 80}],
            "fundamental_screen_candidates": [
                {"symbol": "BOTH", "forward_pe": 18},
                {"symbol": "FUND", "forward_pe": 20},
            ],
        })

        by_symbol = {item["symbol"]: item for item in candidates}
        self.assertEqual(set(by_symbol), {"BOTH", "FUND"})
        self.assertEqual(len(by_symbol["BOTH"]["triggers"]), 2)
        self.assertEqual(by_symbol["FUND"]["strategy_type"], "Fundamental Screen")

    def test_rotate_sell_side_gets_hold_metrics_and_fundamentals(self):
        candidates = collect_qualitative_candidates({
            "actions": [
                {"action": "HOLD", "symbol": "MSFT", "current_price": 530, "pnl_pct": 17.4,
                 "momentum": -0.5, "alpha_1y": 5.0},
                {"action": "ROTATE", "sell_symbol": "MSFT", "sell_price": 530, "sell_momentum": -0.5,
                 "sell_pnl_pct": 17.4, "sell_holding_days": 124, "buy_symbol": "STX",
                 "buy_price": 644, "buy_momentum": 56.1, "buy_alpha_1y": 141},
            ],
            "candidate_fundamentals": {
                "MSFT": {"forward_pe": 28, "revenue_growth": 0.19, "fetched_date": "2026-11-01"},
            },
        })

        by_symbol = {item["symbol"]: item for item in candidates}
        msft, stx = by_symbol["MSFT"]["metrics"], by_symbol["STX"]["metrics"]
        self.assertEqual(msft["forward_pe"], 28)
        self.assertEqual(msft["revenue_growth"], 0.19)
        self.assertEqual(msft["pnl_pct"], 17.4)
        self.assertEqual(msft["holding_days"], 124)
        self.assertTrue(msft["held"])
        self.assertNotIn("fetched_date", msft)
        self.assertEqual(stx["momentum"], 56.1)
        self.assertEqual(stx["current_price"], 644)

    def test_explicit_caller_model_is_passed_to_child(self):
        command = _build_hermes_command(
            "research",
            {
                "HERMES_BIN": "/usr/bin/hermes",
                "QT_QUALITATIVE_PROVIDER": "openai-codex",
                "QT_QUALITATIVE_MODEL": "gpt-5.5",
                "GEMINI_API_KEY": "must-not-be-used-as-routing",
            },
        )

        self.assertEqual(command[0:2], ["/usr/bin/hermes", "chat"])
        self.assertEqual(command[command.index("--provider") + 1], "openai-codex")
        self.assertEqual(command[command.index("--model") + 1], "gpt-5.5")
        self.assertNotIn("--ignore-user-config", command)
        self.assertNotIn("must-not-be-used-as-routing", command)

    def test_default_uses_hermes_profile_instead_of_environment_key_guess(self):
        command = _build_hermes_command("research", {"GEMINI_API_KEY": "not-a-model-setting"})

        self.assertNotIn("--ignore-user-config", command)
        self.assertNotIn("--provider", command)
        self.assertNotIn("--model", command)

    def test_json_decoder_handles_clean_and_fenced_output(self):
        parsed, error = _decode_json('```json\n{"date":"2026-09-29"}\n```')

        self.assertEqual(parsed, {"date": "2026-09-29"})
        self.assertIsNone(error)
        self.assertEqual(_extract_json('{"ok": true}'), {"ok": True})

    def test_invalid_json_has_location_diagnostic_and_fails_closed(self):
        parsed, error = _decode_json('{"analyses": [}\n')

        self.assertIsNone(parsed)
        self.assertIsNotNone(error)
        self.assertIn("line=1", error or "")
        self.assertIn("col=", error or "")
        self.assertIsNone(_extract_json('{"analyses": [}\n'))

    def test_generation_returns_none_and_reports_parse_error(self):
        actions = {
            "date": "2026-09-29",
            "actions": [{"symbol": "TEST", "rsi": 80}],
        }
        output = StringIO()
        with patch(
            "src.qualitative.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout='{"analyses": [}\n', stderr=""),
        ), redirect_stdout(output):
            result = generate_qualitative_data(actions)

        self.assertIsNone(result)
        self.assertIn("JSON 格式錯誤 line=1", output.getvalue())

    def test_generation_splits_packets_into_batches_and_merges(self):
        symbols = [f"S{i:02d}" for i in range(10)]
        actions = {"date": "2026-11-09", "actions": [{"symbol": s, "rsi": 80} for s in symbols]}

        def fake_run(command, **_kwargs):
            prompt = command[command.index("-q") + 1]
            batch = [s for s in symbols if f'"symbol": "{s}"' in prompt]
            analyses = [{
                "symbol": s, "quant_action_override": "confirm", "final_recommendation": "ok",
                "core_thesis": "t", "counter_case": "c", "evidence": [], "invalidation_conditions": [],
            } for s in batch]
            return SimpleNamespace(returncode=0, stdout=json.dumps({"analyses": analyses}), stderr="")

        with patch("src.qualitative.subprocess.run", side_effect=fake_run) as run, redirect_stdout(StringIO()):
            result = generate_qualitative_data(actions)

        self.assertEqual(run.call_count, 2)
        self.assertEqual([a["symbol"] for a in result["analyses"]], symbols)

    def test_generation_rejects_document_class_in_evidence_type(self):
        actions = {
            "date": "2026-09-29",
            "actions": [{"symbol": "TEST", "rsi": 80}],
        }
        payload = {
            "analyses": [{
                "symbol": "TEST",
                "quant_action_override": "confirm",
                "final_recommendation": "待觀察",
                "core_thesis": "thesis",
                "counter_case": "counter case",
                "evidence": [{"type": "company earnings release"}],
                "invalidation_conditions": [],
            }],
        }
        output = StringIO()
        with patch(
            "src.qualitative.subprocess.run",
            return_value=SimpleNamespace(
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
            ),
        ), redirect_stdout(output):
            result = generate_qualitative_data(actions)

        self.assertIsNone(result)
        self.assertIn("evidence.type 必須是", output.getvalue())


if __name__ == "__main__":
    unittest.main()
