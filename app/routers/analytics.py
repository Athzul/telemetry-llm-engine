"""REST API routes for telemetry ingestion, hybrid LLM analysis, and SOP guardrails."""

import csv
import io
import json
from pathlib import Path
import uuid
from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..engine import analyzer, conversation_manager
from ..schemas import AlertRule, AnalyzeRequest, AnalyzeResponse, HealthResponse, TelemetryDataset

router = APIRouter(prefix="/api/v1", tags=["Telemetry LLM Analytics"])

# In-memory default dataset & alert rules store (zero-config local demo)
_STORE: Dict[str, Any] = {
    "dataset": None,
    "rules": [
        {
            "parameter": "THRUST BEARING TEMP",
            "threshold": 75.0,
            "comparison": ">=",
            "unit": None,
            "first_line_action": "Verify bearing oil level, oil cooler outlet temperature, and cooling water pressure.",
            "engineering_action": "Perform thermal trend review and inspect thrust pad load distribution during next planned outage.",
        }
    ],
}

_DEFAULT_SYNTHETIC_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "synthetic_telemetry.json"


def _ensure_default_dataset() -> Dict[str, Any] | None:
    if _STORE["dataset"] is None and _DEFAULT_SYNTHETIC_PATH.exists():
        with _DEFAULT_SYNTHETIC_PATH.open("r", encoding="utf-8") as fh:
            _STORE["dataset"] = json.load(fh)
    return _STORE["dataset"]


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Return API status, Ollama liveness, and loaded dataset summary."""
    ds = _ensure_default_dataset()
    return HealthResponse(
        status="ok",
        ollama_connected=analyzer.test_connection(),
        ollama_model=analyzer.model_name,
        dataset_loaded=ds is not None,
        dataset_rows=len(ds["rows"]) if ds else 0,
        active_rules=len(_STORE["rules"]),
    )


@router.post("/datasets/upload")
async def upload_csv_dataset(file: UploadFile = File(...)):
    """Upload a generic CSV telemetry file (column 0 must be timestamp)."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv telemetry files are supported.")

    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8-sig")
    reader = list(csv.reader(io.StringIO(text)))
    if len(reader) < 2 or len(reader[0]) < 2:
        raise HTTPException(status_code=400, detail="CSV must include a header row and at least one data row.")

    _STORE["dataset"] = {"headers": reader[0], "rows": reader[1:]}
    return {
        "status": "uploaded",
        "filename": file.filename,
        "columns": len(reader[0]),
        "rows": len(reader) - 1,
    }


@router.post("/datasets/json")
def load_json_dataset(dataset: TelemetryDataset):
    """Load a telemetry dataset directly via JSON payload."""
    _STORE["dataset"] = dataset.model_dump()
    return {
        "status": "loaded",
        "columns": len(dataset.headers),
        "rows": len(dataset.rows),
    }


@router.get("/rules", response_model=List[AlertRule])
def list_alert_rules():
    """List active threshold guardrail rules."""
    return _STORE["rules"]


@router.post("/rules", response_model=AlertRule)
def add_alert_rule(rule: AlertRule):
    """Add a new threshold guardrail SOP rule."""
    rule_dict = rule.model_dump()
    _STORE["rules"].append(rule_dict)
    return rule_dict


@router.delete("/rules")
def clear_alert_rules():
    """Clear all active alert rules."""
    _STORE["rules"].clear()
    return {"status": "cleared"}


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_telemetry(req: AnalyzeRequest):
    """Run the Hybrid Deterministic + Local LLM analysis pipeline with session memory."""
    session_id = req.session_id or str(uuid.uuid4())
    conv = conversation_manager.get_conversation(session_id)

    dataset = req.dataset.model_dump() if req.dataset else (conv.get("dataset") or _ensure_default_dataset())
    if not dataset:
        raise HTTPException(
            status_code=400,
            detail="No dataset loaded. Upload a CSV via /api/v1/datasets/upload or include 'dataset' in the request.",
        )

    rules = (
        [r.model_dump() for r in req.alert_rules]
        if req.alert_rules is not None
        else _STORE["rules"]
    )

    history = conv.get("messages", [])
    result = analyzer.analyze(
        data=dataset,
        user_question=req.question,
        conversation_history=history,
        alert_rules=rules,
    )

    conversation_manager.set_context(session_id, dataset=dataset, alert_rules=rules)
    conversation_manager.add_message(session_id, "user", req.question)
    conversation_manager.add_message(session_id, "assistant", result["ai_narrative"] or result["deterministic_report"])

    return AnalyzeResponse(session_id=session_id, **result)


@router.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    """Clear conversation history for a session."""
    existed = conversation_manager.clear_conversation(session_id)
    return {"session_id": session_id, "cleared": existed}
