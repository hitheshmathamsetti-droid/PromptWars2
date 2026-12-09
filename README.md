# AI-Powered Emergency Response & Supply Chain Coordination Platform

A modular Python 3.11+ disaster logistics and emergency coordination platform combining **deterministic geospatial, demand, and NetworkX routing engines** with **5 specialized `google-genai` (`gemini-3.8-flash`) AI agents**, a **FastAPI** backend with offline-first comms queuing, and an **accessible Streamlit + Folium Command Center**.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit + Folium Command Center (app/ui/dashboard.py)"] -->|"REST + X-Role / X-Role-Secret"| API["FastAPI Backend (app/api/main.py)"]
    UI -->|"Chat Commands"| ASSIST["AI Assistant Endpoint (/assistant/command)"]
    API --> STORE["PlatformState & Offline Comms Queue (app/api/state.py)"]
    ASSIST --> COORD["CoordinatorAgent (app/agents/coordinator_agent.py)"]
    STORE --> COORD

    COORD -->|"1. Watchdog & 1-Tap SOS"| SAFETY["SafetyAgent (app/agents/safety_agent.py)"]
    COORD -->|"2. Weather & 2-Tap Reports"| WEATHER["WeatherAgent (app/agents/weather_agent.py)"]
    COORD -->|"3. Triage & Split Orders"| INV["InventoryAgent (app/agents/inventory_agent.py)"]
    COORD -->|"4. Route & Vehicle Match"| ROUTE["RoutingAgent (app/agents/routing_agent.py)"]

    WEATHER --> RISK["Risk Engine (app/engines/risk_engine.py)"]
    INV --> DEMAND["Demand Engine (app/engines/demand_engine.py)"]
    ROUTE --> NETX["NetworkX Routing Engine (app/engines/routing_engine.py)"]

    SAFETY -.->|"Interactions API + Fallback"| LLM["GeminiAgentClient (models/gemini-3.8-flash)"]
    WEATHER -.-> LLM
    INV -.-> LLM
    ROUTE -.-> LLM
    COORD -.-> LLM

    SEED["Seeded Scenario Data (app/data/seed_scenario.py)"] --> STORE
    MODELS["Strict Pydantic v2 Schemas (app/models/schemas.py)"] --> API
    MODELS --> COORD
```

---

## Project Structure

```text
app/
├── agents/
│   ├── base.py                 # Gemini 3.8 Flash structured JSON client + deterministic fallback
│   ├── weather_agent.py        # Weather + 2-tap field report danger monitoring
│   ├── inventory_agent.py      # Triage-ranked multi-supplier partial split fulfillment
│   ├── routing_agent.py        # Vehicle assignment, selection, and dynamic rerouting
│   ├── safety_agent.py         # 1-tap SOS + stalled-team watchdog auto-reassignment
│   └── coordinator_agent.py    # Multi-agent orchestrator, HITL (>75% danger) gate & trace
├── engines/
│   ├── risk_engine.py          # 0-100 danger_rate from weather, hazards, and 2-tap reports
│   ├── demand_engine.py        # Camp burn-rate countdowns (hours_remaining) & triage scoring
│   └── routing_engine.py       # NetworkX A*/Dijkstra avoidance, rerouting & vehicle types
├── models/
│   └── schemas.py              # Strict Pydantic v2 domain models (extra="forbid", strict=True)
├── api/
│   ├── main.py                 # FastAPI endpoints, role auth, rate limiter, simulator, assistant
│   └── state.py                # Thread-safe state store & Internet/BLE/FM offline packet queue
├── ui/
│   ├── api_client.py           # Typed FastAPI HTTP client with role headers
│   ├── map_builder.py          # Accessible Folium map (icons, patterns, text danger badges)
│   └── dashboard.py            # Streamlit Command Center & AI Assistant sidebar
└── data/
    └── seed_scenario.py        # Seeded warehouses, ready hubs, camps, teams & danger zones
tests/
├── test_schemas.py
├── test_engines.py
├── test_agents.py
├── test_api.py
├── test_agents_and_api.py
└── test_ui.py
```

---

## Setup Instructions

1. **Create and activate a Python 3.11+ virtual environment:**

   Windows PowerShell:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables (never hardcode API keys):**

   Copy `.env.example` to `.env` and fill in your values:
   ```env
   GEMINI_API_KEY=your_key_here
   APP_ROLE_SECRET=dev-secret
   ```
   > **Note:** If `GEMINI_API_KEY` is omitted, set to `your_key_here`, or rate-limited, all 5 AI agents and the AI Assistant automatically switch to their deterministic rule-based fallbacks.

---

## One-Command Run & Test Commands

### Run the Full Test Suite (Offline, Fast)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Run Backend + Command Center UI (One-Command PowerShell Launch)
Start FastAPI in the background and launch Streamlit in one command:
```powershell
Start-Process .\.venv\Scripts\python.exe -ArgumentList "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", "8000"; .\.venv\Scripts\python.exe -m streamlit run app/ui/dashboard.py
```

Or run them in separate terminals:
- **Backend API:** `.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload`
- **Command Center UI:** `.\.venv\Scripts\python.exe -m streamlit run app/ui/dashboard.py`

---

## Engineering & Evaluation Matrix

| Dimension | Implementation Highlights |
| :--- | :--- |
| **Code Quality** | Modular separation across `models/`, `engines/`, `agents/`, `api/`, `ui/`, and `data/`; strict Pydantic v2 validation (`StrictSchema` with `strict=True`, `extra="forbid"`); shared `GeminiAgentClient` base (`client.interactions.create`) eliminates duplicate SDK/fallback code across all 5 agents. |
| **Security** | Secrets loaded solely from `.env` via `python-dotenv` (`.env` excluded in `.gitignore`); `X-Role` (`HQ_COMMANDER`, `FIELD_RESPONDER`, `SUPPLIER`) and `X-Role-Secret` header enforcement on every operational endpoint; sliding-window rate limiting (`429` + `Retry-After`) on SOS and dispatch endpoints; strict input validation. |
| **Efficiency** | Token-efficient hybrid architecture: deterministic math (`risk_engine`, `demand_engine`, `routing_engine` with NetworkX A*/Dijkstra) runs locally with zero LLM tokens, invoking `models/gemini-3.8-flash` via the Interactions API only with compact structured JSON summaries and falling back cleanly when rate-limited or offline. |
| **Testing** | 39 automated tests across `tests/test_schemas.py`, `tests/test_engines.py`, `tests/test_agents.py`, `tests/test_api.py`, `tests/test_agents_and_api.py`, and `tests/test_ui.py` covering danger scoring, burn-rate math, flood rerouting, multi-supplier partial splitting, SOS watchdog, HITL >75% holds, offline BLE/FM sync, role rejection, mocked Gemini Interactions calls, and headless Streamlit `AppTest` rendering. |
| **Accessibility** | Non-color-only visual encoding throughout the UI and Folium map: danger levels pair colors with distinct icons, dashed/dotted/solid line and circle patterns, and explicit text badges (`HIGH 85%`, `MED 50%`, `SAFE 12%`, `BLOCKED 100%`, `FLOODED 72%`); real labels on all inputs, `alt=` descriptions on tables, keyboard-operable native controls, and an expandable tabular view of map data. |
| **Problem Statement Alignment** | End-to-end disaster supply chain loop: 2-tap responder field reports (`Flooded`, `Blocked`, `Safe`), 1-tap SOS + stalled-team watchdog auto-reassignment, ready-hub + regional partial order splitting, vehicle recommendations (`standard_truck`, `4x4_high_clearance`, `inflatable_boat`, `drone_airdrop`), `danger_rate > 75` HITL sign-off, 4 live disaster simulations, offline-first `INTERNET -> BLE_MESH_QUEUE -> FM_BROADCAST_RECEIVE_ONLY` packet syncing, and an action-oriented AI Assistant. |
