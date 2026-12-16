"""Offline unit & integration test suite for Industrial Telemetry Hybrid LLM Engine.

Runs completely offline (no live Ollama server required) using mocked HTTP
responses, compatible with both ``pytest`` and ``python3 -m unittest``.
"""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.engine import (
    ConversationManager,
    DataStatsBuilder,
    HybridLLMAnalyzer,
    LIMITS,
    OllamaClient,
    PARAMETER_MATRIX,
)
from app.engine.guardrails import build_mandatory_sop_block, detect_policy_alerts
from app.engine.nlp import (
    QueryIntent,
    classify_intent,
    detect_time_specific_request,
    detect_trending_mode,
    extract_date_month_year_filters,
    extract_date_range_filters,
)
from app.engine.preprocessing import detect_unit_from_name, safe_float

FIXTURE_PATH = ROOT / "tests" / "fixtures" / "synthetic_telemetry.json"


class TestHybridLLMEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with FIXTURE_PATH.open("r", encoding="utf-8") as fh:
            cls.sample_data = json.load(fh)
        cls.sample_rules = [
            {
                "parameter": "THRUST BEARING TEMP",
                "threshold": 75.0,
                "comparison": ">=",
                "unit": None,
                "first_line_action": "Inspect bearing lubrication oil pressure and cooling flow.",
                "engineering_action": "Schedule bearing pad thermal inspection.",
            }
        ]

    # ── Config & Preprocessing ───────────────────────────────────────────────

    def test_config_loaded_from_json(self):
        self.assertIn("THRUST BEARING TEMP", PARAMETER_MATRIX)
        self.assertIn("THRUST BEARING TEMP", LIMITS)
        self.assertEqual(LIMITS["THRUST BEARING TEMP"]["alarm"], 75.0)

    def test_preprocessing_helpers(self):
        self.assertEqual(safe_float("74,5"), 74.5)
        self.assertIsNone(safe_float("N/A"))
        self.assertEqual(detect_unit_from_name("Unit 2 Thrust Bearing Temp"), "2")
        self.assertEqual(detect_unit_from_name("TX3 Transformer Winding Temp"), "3")
        self.assertIsNone(detect_unit_from_name("Ambient Temperature"))

    # ── Deterministic Stats & Sensor Fault Filtering ─────────────────────────

    def test_stats_filters_plc_overflow_faults(self):
        stats = DataStatsBuilder.build_stats(
            self.sample_data["headers"], self.sample_data["rows"]
        )
        per_param = stats["per_param"]

        # Unit 3 had a simulated 32768.0 PLC overflow fault; engine must filter it out
        u3_thrust = per_param["Unit 3 Thrust Bearing Temp"]
        self.assertLess(u3_thrust["max"], 200.0)

        # Unit 1 had a deliberate 79.4°C thermal spike; engine must preserve it
        u1_thrust = per_param["Unit 1 Thrust Bearing Temp"]
        self.assertAlmostEqual(u1_thrust["max"], 79.4, places=1)

    # ── NLP Intent & Date Parsing ────────────────────────────────────────────

    def test_nlp_intent_classification(self):
        self.assertEqual(classify_intent("Compare Unit 1 vs Unit 2"), QueryIntent.COMPARISON)
        self.assertEqual(classify_intent("Which unit has the best efficiency?"), QueryIntent.EFFICIENCY)
        self.assertEqual(classify_intent("What is the average power?"), QueryIntent.AVERAGE)
        self.assertEqual(classify_intent("Show readings at 14:00"), QueryIntent.TIME_SNAPSHOT)
        self.assertEqual(detect_trending_mode("Show top 5 highest peaks"), "top")

    def test_nlp_bilingual_date_parsing(self):
        dr, mr, yr = extract_date_range_filters("Analyze 01/03/2026 to 02/03/2026")
        self.assertEqual(dr, ("01/03/2026", "02/03/2026"))
        self.assertIsNone(mr)
        self.assertIsNone(yr)

        df, mf, yf = extract_date_month_year_filters("Check Unit 1 in March 2026")
        self.assertIsNone(df)
        self.assertEqual(mf, 3)
        self.assertEqual(yf, 2026)

        self.assertEqual(detect_time_specific_request("Readings at 14:00"), "14:00")
        self.assertEqual(detect_time_specific_request("Data pukul 08.30"), "08:30")

    # ── Guardrail Policy Checker ─────────────────────────────────────────────

    def test_policy_guardrail_detects_violation(self):
        stats = DataStatsBuilder.build_stats(
            self.sample_data["headers"], self.sample_data["rows"]
        )
        triggered = detect_policy_alerts(
            stats["per_param"],
            ["Unit 1 Thrust Bearing Temp"],
            self.sample_rules,
        )
        self.assertEqual(len(triggered), 1)
        sop = build_mandatory_sop_block(triggered)
        self.assertIn("MANDATORY OPERATING RECOMMENDATIONS", sop)
        self.assertIn("Inspect bearing lubrication oil pressure", sop)

    # ── Conversation Session Manager ─────────────────────────────────────────

    def test_session_manager_sliding_window(self):
        mgr = ConversationManager(max_messages=4)
        for i in range(6):
            mgr.add_message("s1", "user", f"msg-{i}")
        conv = mgr.get_conversation("s1")
        self.assertEqual(len(conv["messages"]), 4)
        self.assertEqual(conv["messages"][0]["content"], "msg-2")
        self.assertTrue(mgr.clear_conversation("s1"))

    # ── OllamaClient Streaming (Mocked) ──────────────────────────────────────

    @patch("app.engine.llm.ollama_client.requests.post")
    def test_ollama_client_streaming_assembly(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.iter_lines.return_value = [
            b'{"response": "Bearing ", "done": false}',
            b'{"response": "temperature elevated.", "done": true}',
        ]
        mock_post.return_value = mock_resp

        client = OllamaClient(model_name="mistral:latest")
        text, reason = client.generate("Test prompt")
        self.assertEqual(reason, "ok")
        self.assertEqual(text, "Bearing temperature elevated.")

    # ── End-to-End Hybrid Orchestrator ───────────────────────────────────────

    def test_hybrid_pipeline_with_mocked_llm_and_guardrail_injection(self):
        mock_client = MagicMock(spec=OllamaClient)
        mock_client.test_connection.return_value = True
        mock_client.generate.return_value = (
            "**DIAGNOSTIC SUMMARY:**\nUnit 1 Thrust Bearing reached 79.40 °C (ALARM).",
            "ok",
        )

        engine = HybridLLMAnalyzer(client=mock_client)
        result = engine.analyze(
            data=self.sample_data,
            user_question="Analyze Unit 1 Thrust Bearing Temp in March 2026",
            alert_rules=self.sample_rules,
        )

        self.assertEqual(result["llm_status"], "ok")
        self.assertEqual(result["alerts_triggered"], 1)
        self.assertIn("79.40", result["deterministic_report"])
        self.assertIn("MANDATORY OPERATING RECOMMENDATIONS", result["deterministic_report"])

        # Verify CRITICAL GUARDRAIL was injected into the prompt sent to Ollama
        sent_prompt = mock_client.generate.call_args.args[0]
        self.assertIn("CRITICAL GUARDRAIL", sent_prompt)
        self.assertIn("Inspect bearing lubrication oil pressure", sent_prompt)

    def test_hybrid_pipeline_offline_fallback(self):
        mock_client = MagicMock(spec=OllamaClient)
        mock_client.test_connection.return_value = False

        engine = HybridLLMAnalyzer(client=mock_client)
        result = engine.analyze(
            data=self.sample_data,
            user_question="Compare efficiency across all units",
        )

        self.assertEqual(result["intent"], QueryIntent.EFFICIENCY.value)
        self.assertEqual(result["llm_status"], "offline_fallback")
        # Unit 2 was configured as most efficient in synthetic generator
        self.assertIn("1. **Unit 2**", result["deterministic_report"])


if __name__ == "__main__":
    unittest.main()
