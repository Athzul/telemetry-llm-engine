"""FastAPI entry point for the Industrial Telemetry Hybrid LLM Engine."""

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .routers import analytics

app = FastAPI(
    title="Industrial Telemetry Hybrid LLM Engine",
    description=(
        "Hybrid Deterministic + Local LLM (Ollama) analytics engine for industrial "
        "time-series telemetry with anti-hallucination pre-aggregation, NLP routing, "
        "verbatim SOP guardrails, and stateful multi-turn sessions."
    ),
    version="1.0.0",
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.include_router(analytics.router)


@app.get("/", tags=["Root"])
def root():
    return {
        "service": "Industrial Telemetry Hybrid LLM Engine",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
