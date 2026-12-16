#!/usr/bin/env python3
"""Interactive CLI demo for the Industrial Telemetry Hybrid LLM Engine.

Runs out-of-the-box on synthetic telemetry data. If local Ollama is running,
synthesizes full LLM diagnostics; otherwise gracefully falls back to
deterministic statistics + SOP guardrail output.

Usage:
    python3 cli_demo.py
    python3 cli_demo.py --question "Compare Unit 1 and Unit 2 Thrust Bearing Temp"
"""

import argparse
import json
from pathlib import Path

from app.engine import HybridLLMAnalyzer, conversation_manager

SYNTHETIC_DATA_PATH = Path(__file__).resolve().parent / "tests" / "fixtures" / "synthetic_telemetry.json"

DEFAULT_ALERT_RULES = [
    {
        "parameter": "THRUST BEARING TEMP",
        "threshold": 75.0,
        "comparison": ">=",
        "unit": None,
        "first_line_action": "Inspect bearing lubrication oil pressure and cooling water inlet flow.",
        "engineering_action": "Review vibration spectrum and schedule bearing pad clearance check.",
    }
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial Telemetry Hybrid LLM CLI Demo")
    parser.add_argument("--data", type=Path, default=SYNTHETIC_DATA_PATH, help="Path to telemetry JSON file")
    parser.add_argument("--question", type=str, default=None, help="Run a single query and exit")
    parser.add_argument("--model", type=str, default=None, help="Override Ollama model name")
    args = parser.parse_args()

    if not args.data.exists():
        print(f"Dataset not found at {args.data}. Run: python3 scripts/generate_synthetic_data.py")
        return

    with args.data.open("r", encoding="utf-8") as fh:
        dataset = json.load(fh)

    engine = HybridLLMAnalyzer(model_name=args.model)
    ollama_ok = engine.test_connection()
    print("=" * 72)
    print("Industrial Telemetry Hybrid LLM Engine — CLI Demo")
    print(f"Dataset : {args.data.name} ({len(dataset['rows'])} rows, {len(dataset['headers']) - 1} channels)")
    print(f"Ollama  : {'CONNECTED (' + engine.model_name + ')' if ollama_ok else 'OFFLINE (Deterministic Fallback Mode)'}")
    print("=" * 72)

    session_id = "cli-session"

    def run_query(q: str) -> None:
        conv = conversation_manager.get_conversation(session_id)
        res = engine.analyze(
            data=dataset,
            user_question=q,
            conversation_history=conv["messages"],
            alert_rules=DEFAULT_ALERT_RULES,
        )
        conversation_manager.add_message(session_id, "user", q)
        conversation_manager.add_message(session_id, "assistant", res["ai_narrative"] or res["deterministic_report"])
        print(f"\n[Intent: {res['intent']} | Alerts: {res['alerts_triggered']} | LLM: {res['llm_status']}]\n")
        print(res["combined_markdown"])
        print("\n" + "-" * 72)

    if args.question:
        run_query(args.question)
        return

    print("Try queries like:")
    print("  - Check Unit 1 Thrust Bearing Temp top 5 peaks in March 2026")
    print("  - Compare efficiency across all units")
    print("  - Show telemetry snapshot at 14:00 for Unit 2")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            q = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        run_query(q)


if __name__ == "__main__":
    main()
