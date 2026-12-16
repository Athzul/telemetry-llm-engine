# Industrial Telemetry Hybrid LLM Engine

A **Hybrid Deterministic + Local LLM Analytics Engine** built with **FastAPI** and **Ollama** for querying, diagnosing, and monitoring industrial time-series sensor telemetry without numerical hallucination.

> **Why Hybrid?** Standard LLMs struggle with raw numerical time-series tables—they miscalculate aggregations, miss threshold breaches, and blow past context windows. This engine separates **deterministic computation** (exact statistics, PLC sensor-fault filtering, alarm/trip delta math, and SOP policy checks) from **LLM synthesis** (natural-language diagnostics, multi-turn Q&A, and engineering recommendations).

---

## System Architecture

```mermaid
flowchart LR
    Q["User Query (EN / ID)"] --> NLP["NLP Intent Router & Date Parser"]
    T["Time-Series Telemetry (CSV / JSON)"] --> PREP["Preprocessing & PLC Fault Filter"]
    NLP --> STATS["Deterministic Stats Engine"]
    PREP --> STATS
    CFG["config/thresholds.json"] --> FMT["Deterministic Formatter & Margin Deltas"]
    STATS --> FMT
    STATS --> GUARD["Policy Guardrail Checker"]
    RULES["Custom SOP Alert Rules"] --> GUARD
    FMT --> PROMPT["Token-Budgeted Prompt Builder"]
    GUARD -->|"Mandatory Verbatim SOP"| PROMPT
    MEM["Thread-Safe TTL Session Memory"] --> PROMPT
    PROMPT --> SEM["Concurrency Semaphore"]
    SEM --> OLLAMA["Local LLM via Ollama (Streaming + Stale-Token Watchdog)"]
    OLLAMA --> OUT["Structured Markdown + AI Narrative"]
    FMT -->|"Graceful Offline Fallback"| OUT
```

---

## Key LLM Engineering Highlights

1. **Anti-Hallucination Hybrid Pipeline (`app/engine/llm/orchestrator.py`)**
   - All quantitative metrics (max, min, mean, standard deviation, top-5 peaks, efficiency rankings, and alarm/trip margin deltas) are computed deterministically in Python (`DataStatsBuilder`) before the LLM is ever invoked.
   - The LLM receives a compact, verified statistical summary and is explicitly instructed to interpret trends rather than recalculate numbers.

2. **Resilient Local LLM Inference (`app/engine/llm/ollama_client.py`)**
   - **Incremental Token Streaming (`stream=True`)**: Prevents HTTP/reverse-proxy timeouts on slower CPU-only hardware.
   - **Stale-Token Watchdog**: Automatically aborts stalled generations if no new token arrives within `OLLAMA_STALE_TOKEN_TIMEOUT` seconds and returns any partial output accumulated so far.
   - **Cached Liveness Probing**: Caches `/api/tags` model availability checks with a TTL to avoid redundant network overhead.
   - **Graceful Offline Fallback**: If Ollama is unavailable, the engine still returns exact deterministic statistics and triggered SOP alerts instead of failing.

3. **Prompt Budgeting & Concurrency Control**
   - **`threading.Semaphore` (`OLLAMA_MAX_CONCURRENT`)**: Caps concurrent local inference calls to prevent CPU/GPU thrashing under multi-user load.
   - **Dynamic Token Budgeting**: Truncates oversized statistical payloads (`MAX_PROMPT_DATA_CHARS`) and dynamically raises `num_predict` when mandatory SOP text must be reproduced verbatim.

4. **Mandatory Verbatim SOP Guardrails (`app/engine/guardrails/policy_checker.py`)**
   - Evaluates configurable threshold rules (`>`, `>=`, `<`, `<=`) against computed telemetry stats.
   - When violated, prepends the exact SOP checklist to the report and injects a `CRITICAL GUARDRAIL` block into the LLM prompt to enforce verbatim compliance.

5. **Bilingual NLP Routing & Entity Resolution (`app/engine/nlp/`)**
   - Classifies query intent (`comparison`, `average`, `efficiency`, `time_snapshot`, `general_analysis`), detects top-5/bottom-5 trending requests, expands technical abbreviations, and parses English/Indonesian date ranges and clock times.

6. **Thread-Safe Multi-Turn Session Memory (`app/engine/llm/session_manager.py`)**
   - Uses `threading.RLock`, amortized TTL expiration sweeps, and a bounded sliding window + character budget to preserve multi-turn context without bloating prompts.

7. **Deterministic Offline Testing (`tests/test_engine.py`)**
   - Full unit and integration test suite running completely offline via mocked Ollama streaming responses and 100% synthetic telemetry data.

---

## Project Structure

```text
telemetry-llm-engine/
├── app/
│   ├── main.py                        # FastAPI app (OpenAPI /docs, GZip)
│   ├── schemas.py                     # Pydantic v2 request/response models
│   ├── routers/
│   │   └── analytics.py               # REST API endpoints (/api/v1/*)
│   └── engine/
│       ├── config_loader.py           # Externalized JSON threshold loader
│       ├── preprocessing/             # Locale-safe float parsing & date filtering
│       ├── stats/                     # Deterministic DataStatsBuilder + PLC fault filter
│       ├── nlp/                       # Bilingual date/time parser & intent router
│       ├── guardrails/                # Threshold alert & mandatory SOP builder
│       └── llm/                       # OllamaClient, SessionManager, Formatter, Orchestrator
├── config/
│   └── thresholds.json                # Generic sensor alarm/trip thresholds
├── scripts/
│   └── generate_synthetic_data.py     # Generates 100% synthetic telemetry (JSON & CSV)
├── tests/
│   ├── fixtures/                      # Generated synthetic telemetry fixtures
│   └── test_engine.py                 # Offline unit & pipeline tests
├── cli_demo.py                        # Interactive CLI demo
├── .env.example                       # Configurable Ollama & budgeting variables
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Optional) Start Local LLM with Ollama

```bash
ollama pull mistral:latest
ollama serve
```

> **No GPU / No Ollama?** You can still run the CLI, API, and test suite immediately—the engine automatically falls back to deterministic analytics + SOP guardrails when Ollama is offline.

### 3. Generate Fresh Synthetic Telemetry Data

```bash
python3 scripts/generate_synthetic_data.py
```

This creates synthetic hourly readings for 3 generic industrial units, including a deliberate thermal alarm spike (`79.4 °C` on Unit 1 Thrust Bearing) and a simulated PLC overflow fault (`32768.0` on Unit 3) to demonstrate outlier filtering.

### 4. Run the Interactive CLI Demo

```bash
python3 cli_demo.py
```

Or run a single query directly:

```bash
python3 cli_demo.py --question "Analyze Unit 1 Thrust Bearing Temp in March 2026"
```

### 5. Run the FastAPI Server

```bash
uvicorn app.main:app --reload
```

Open interactive Swagger documentation at **http://localhost:8000/docs**.

#### Example API Request

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-01",
    "question": "Compare Unit 1 and Unit 2 Thrust Bearing Temp and check alarm margins"
  }'
```

---

## Running Tests

Runs completely offline (no Ollama server required):

```bash
pytest -v
# or using Python's built-in test runner:
python3 -m unittest discover -s tests -v
```

---

## Configuration

Copy `.env.example` to `.env` to tune local LLM behavior for your hardware:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama REST API base URL |
| `OLLAMA_MODEL` | `mistral:latest` | Local model tag pulled in Ollama |
| `OLLAMA_NUM_CTX` | `4096` | Context window size (lower for CPU-only) |
| `OLLAMA_NUM_PREDICT` | `768` | Default max output tokens |
| `OLLAMA_STALE_TOKEN_TIMEOUT` | `180` | Watchdog abort timeout (seconds) |
| `OLLAMA_MAX_CONCURRENT` | `2` | Semaphore cap for concurrent LLM calls |
| `MAX_PROMPT_DATA_CHARS` | `2000` | Prompt character budget for computed metrics |
| `OLLAMA_INJECT_REFERENCE` | `0` | Set `1` to inject domain reference text |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
