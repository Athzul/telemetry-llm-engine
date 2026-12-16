"""Pydantic v2 request and response schemas for the Telemetry LLM Engine API."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AlertRule(BaseModel):
    parameter: str = Field(..., examples=["THRUST BEARING TEMP"])
    threshold: float = Field(..., examples=[75.0])
    comparison: Literal[">", ">=", "<", "<="] = ">"
    unit: Optional[str] = Field(None, examples=["1"])
    first_line_action: str = Field(
        ...,
        examples=["Inspect lubrication oil pressure and cooling water flow immediately."],
    )
    engineering_action: str = Field(
        default="",
        examples=["Schedule vibration spectrum analysis and bearing pad inspection."],
    )


class TelemetryDataset(BaseModel):
    headers: List[str] = Field(..., min_length=2)
    rows: List[List[Any]] = Field(..., min_length=1)


class AnalyzeRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        examples=["Compare Unit 1 and Unit 2 Thrust Bearing Temp and check alarm margins"],
    )
    session_id: Optional[str] = Field(None, examples=["demo-session-01"])
    dataset: Optional[TelemetryDataset] = None
    alert_rules: Optional[List[AlertRule]] = None


class AnalyzeResponse(BaseModel):
    session_id: str
    intent: str
    filter_info: str
    target_parameters: List[str]
    alerts_triggered: int
    llm_status: str
    deterministic_report: str
    ai_narrative: str
    combined_markdown: str


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    ollama_model: str
    dataset_loaded: bool
    dataset_rows: int
    active_rules: int
