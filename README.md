# TwiggyGenie

An agentic food-ordering assistant built with **FastAPI**, **SQLAlchemy**, **SQLite**, **Pydantic v2**, and **Google Gemini**. TwiggyGenie pairs a hardened REST backend (restaurant/dish discovery, server-side dietary & allergen enforcement, cart consistency, and transactional orders) with a provider-independent LLM orchestrator, application-owned confirmation gates, an interactive CLI, and both deterministic and controlled live evaluation harnesses.

> **Project status:** Backend APIs, agent orchestration, security controls, CLI, and evaluation frameworks are implemented and verified with **272 passing automated tests** (mocked LLM / isolated temporary SQLite databases) plus a **10/10 controlled live Gemini smoke test** (`gemini-3.5-flash-lite`, disposable DB, 0 orders created). No frontend or real payment processing is implemented yet.
>
> **Quick links:** [Submission Overview (SUBMISSION.md)](SUBMISSION.md) · [5–7 Minute Demo Guide (DEMO.md)](DEMO.md)

---

## Key Features

### Restaurant, Menu & Dish Discovery
- **Restaurant name search & filtering (`GET /api/restaurants/`)** — Case-insensitive partial name matching (`query`, max 100 chars), city, cuisine, and open/closed filters combined with AND semantics and deterministic ordering (`rating DESC, name ASC, id ASC`).
- **Authenticated menu retrieval & compatibility (`GET /api/restaurants/{restaurant_id}/menu`)** — Sends the user's bearer token so the backend returns structured `compatibility` metadata (`is_compatible`, `diet_compatible`, `allergen_compatible`, `allergen_metadata_status`, `conflicting_allergens`, `reasons`). Missing or malformed compatibility metadata is treated as `"unknown"` (never assumed safe).
- **Dish search with authoritative dietary/allergen enforcement (`GET /api/dishes/search`)** — Supports free-text query, city, restaurant ID, price, spice range (`0..5`), preparation time, open-only toggle, dietary restriction (`veg`, `jain`, `eggetarian`, `nonveg`), and allergen exclusions (normalizing aliases such as `peanuts → peanut`, `tree nuts → tree_nut`, `eggs → egg`). Callers cannot weaken the user's stored profile restrictions.

### Cart, Checkout & Order Management
- **Consistent shopping cart** — User-isolated CRUD, single-restaurant enforcement, open-restaurant validation on add and update, `INNER JOIN` cart view (no N+1 queries), DB-level `UNIQUE(user_id, dish_id)`, **server-side dietary & allergen enforcement** on `POST /api/cart/items`, and **`1..100` quantity bounds** enforced at both the agent tool schema and FastAPI API boundary (including cumulative `POST` increments).
- **Transactional checkout & confirmation gates** — Atomic order creation with optional `expected_total` TOCTOU precondition, DB-derived prices, dish-name/price snapshots, cart clearing only on commit, and full rollback on failure. Checkout and cancellation are gated by single-use, TTL-expiring, application-owned `PendingConfirmation` / `PendingCancelConfirmation` objects bound to SHA-256 fingerprints of authoritative backend state:
  - Standard order confirmation requires exact `YES` in the CLI.
  - High-value orders strictly above **`₹2,000`** require a second independent `CONFIRM` bound to the same cart fingerprint.
- **Order history, details & eligible cancellation** — Newest-first paginated order list (`GET /api/orders/`), snapshot-preserving order detail (`GET /api/orders/{order_id}`), and customer cancellation (`PATCH /api/orders/{order_id}/cancel`) restricted to user-owned `pending` orders (`409` otherwise).

### Agent Intelligence, Safety & Reliability
- **Provider-independent orchestrator (`agent/orchestrator.py`)** — Manages multi-turn conversation loops, 12 Pydantic-validated tools (`extra="forbid"`; token issuance `POST /api/eval/token` is excluded), atomic tool-call/response history grouping, pre-execution `max_tool_calls_per_turn` guards, and structured `ProviderFailure` diagnostics on malformed model responses.
- **Google Gemini adapter (`agent/providers/gemini.py`)** — Official `google-genai` SDK integration with OpenAPI schema conversion (preserving `Field(description=...)` metadata while stripping unsupported JSON Schema keywords), unique monotonic fallback call IDs, thought-signature preservation, bounded `{429, 503}` retries with exponential backoff and jitter, and credential redaction.
- **Pinned profile context (`agent/orchestrator.py`, `agent/prompts.py`)** — Extracts only validated, non-secret profile fields (`city`, `diet`, `allergens`, `budget`) from successful `get_user_profile` responses, rejecting control characters and unsupported diet values. Fresh responses unconditionally replace or clear stale context, and the JSON block is pinned in the system prompt so restrictions survive history trimming.
- **Untrusted database content framing** — Catalog, cart, and order tool outputs (`search_restaurants`, `get_restaurant_menu`, `search_dishes`, `add_to_cart`, `view_cart`, `list_orders`, `get_order_details`, and nested `place_order.cart`) are wrapped once in an explicit `{"untrusted_data": true, ...}` envelope instructing the model never to treat DB text as instructions.
- **Hardened authentication** — 256-bit random bearer tokens (`secrets.token_urlsafe(32)`), stored strictly as SHA-256 hex digests, verified with `hmac.compare_digest()`, with configurable expiry (`TWIGGY_TOKEN_TTL_SECONDS`).

---

## Architecture

Request flow: **User → CLI / Evaluator → `TwiggyOrchestrator` → LLM Provider (`GeminiProvider`) / Validated Tools → `TwiggyBackendClient` → FastAPI Backend → SQLite**.

```mermaid
flowchart LR
    User["User (CLI / Evaluator)"] --> Entry["agent/cli.py or Eval Runners"]
    Entry --> Orch["TwiggyOrchestrator\n(agent/orchestrator.py)"]
    Orch <--> LLM["LLMProvider Interface\n(agent/llm.py)"]
    LLM <--> Gemini["GeminiProvider\n(agent/providers/gemini.py)"]
    Orch --> Safety["Confirmation Gates\n(agent/safety.py)"]
    Orch --> Tools["12 Validated Tools\n(agent/tools.py)"]
    Tools --> Client["TwiggyBackendClient\n(agent/client.py)"]
    Safety -. "human YES / CONFIRM only" .-> Client
    Client --> API["FastAPI Backend\n(backend/app/main.py)"]
    API --> DB[("SQLite\nbackend/twiggy.db or\nTWIGGY_DATABASE_URL")]
```

### Repository Structure

```text
TwiggyGenie/
├── README.md
├── .env.example                       # Safe template (copy to .env; never commit .env)
├── .gitignore                         # Excludes .env, *.db, caches, IDE files, live eval reports
├── pytest.ini                         # testpaths = tests, pythonpath = backend
├── dataset/                           # Supplied catalog & evaluation dataset
├── frontend/                          # Placeholder (not yet implemented)
├── agent/
│   ├── requirements.txt               # google-genai, httpx, pydantic, python-dotenv
│   ├── config.py                      # AgentConfig + .env loader
│   ├── client.py                      # Authenticated HTTP client (tokens kept in memory)
│   ├── tools.py                       # 12 Pydantic-validated backend tools
│   ├── safety.py                      # Cart/order fingerprinting & PendingConfirmation state
│   ├── prompts.py                     # System prompt, profile framing & untrusted wrapping
│   ├── llm.py                         # Provider-independent LLMProvider interface
│   ├── orchestrator.py                # Multi-turn loop, atomic history & pinned profile
│   ├── providers/gemini.py            # Google Gemini adapter (retries, thought signatures)
│   ├── cli.py                         # Interactive terminal chat (--model, preflight, summaries)
│   ├── eval_runner.py                 # Single-turn intent evaluator (40 intents)
│   ├── multi_turn_eval.py             # Deterministic multi-turn evaluator (10 scenarios)
│   ├── live_eval.py                   # Controlled live Gemini single-turn evaluator
│   └── live_multi_turn_eval.py        # Controlled live Gemini multi-turn evaluator (5 scenarios)
├── backend/
│   ├── requirements.txt               # fastapi, uvicorn[standard], sqlalchemy, pydantic, pytest, httpx
│   ├── create_tables.py               # Creates tables for fresh DBs
│   ├── import_dataset.py              # Seeds restaurants.json & dishes.json
│   ├── verify_database.py             # Row count & sample record check
│   ├── migrations/
│   │   ├── add_cart_user_dish_unique.py   # Legacy single-purpose cart migration
│   │   └── migrate_auth_and_cart.py       # Unified backup-first safe migration
│   └── app/
│       ├── main.py                    # FastAPI app, /, /api/auth/me, router registration
│       ├── database.py                # TWIGGY_DATABASE_URL override, SQLite FK pragma, get_db
│       ├── auth.py                    # Token generation, SHA-256 hashing, TTL expiry
│       ├── dependencies.py            # DBSession, CurrentUser, OptionalCurrentUser aliases
│       ├── models/                    # SQLAlchemy models (user, restaurant, dish, cart, order)
│       ├── schemas/                   # Pydantic v2 schemas (user, restaurant, dish, cart, order)
│       ├── routes/                    # evaluation, restaurants, dishes, cart, orders
│       └── services/                  # order_service.py, search.py
└── tests/                             # 22 modules, 272 tests (isolated tmp_path SQLite DBs)
```

---

## Setup

### 1. Prerequisites
- Python 3.12+
- A Google Gemini API key (only needed for live CLI chat and optional live evaluations; **not** required for `pytest`).

### 2. Virtual environment & dependencies (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r backend\requirements.txt
pip install -r agent\requirements.txt
```

### 3. Environment configuration
Copy `.env.example` to `.env` in the repository root and fill in your local values (never commit `.env` or real secrets):
```powershell
Copy-Item .env.example .env
```

| Variable | Default | Used By | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | *(required for live)* | Agent / Gemini | Google Gemini API key (loaded from env or `.env`; never logged). |
| `TWIGGY_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Agent / Gemini | Default Gemini model (overridable via `--model` on CLI and eval runners). |
| `TWIGGY_BACKEND_URL` | `http://127.0.0.1:8000` | Agent Client | Base URL of the running FastAPI backend. |
| `TWIGGY_REQUEST_TIMEOUT_SECONDS` | `10.0` | Agent Client | HTTP request timeout in seconds (`> 0`). |
| `TWIGGY_HIGH_VALUE_THRESHOLD` | `2000` | Agent Safety | Orders strictly above this amount (`₹`) require a second confirmation. |
| `TWIGGY_MAX_TOOL_CALLS_PER_TURN` | `8` | Orchestrator | Upper bound on tool calls per user message (`> 0`). |
| `TWIGGY_MAX_HISTORY_MESSAGES` | `40` | Orchestrator | Max retained conversation messages (`>= 2`). |
| `TWIGGY_TOKEN_TTL_SECONDS` | `86400` | Backend | Bearer token lifetime in seconds (`0` disables expiry). |
| `TWIGGY_BEARER_TOKEN` | *(required for CLI)* | `agent/cli.py` | Development bearer token for CLI authentication. |
| `TWIGGY_DATABASE_URL` | *(optional)* | Backend | SQLAlchemy DB URL override. Defaults to `sqlite:///backend/twiggy.db` when unset or blank. |

### 4. Initialize a fresh database
```powershell
cd backend
python create_tables.py
python import_dataset.py
python verify_database.py
cd ..
```

*(For older databases missing `users.token_expires_at`, SHA-256 hashed tokens, or `uq_cart_user_dish`, run `python migrations/migrate_auth_and_cart.py --db-path twiggy.db` from `backend/`.)*

---

## Running the Application

### 1. Start the backend server
```powershell
cd backend
python -m uvicorn app.main:app --reload
```
- API base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

To run against a disposable demo database instead of `backend/twiggy.db`:
```powershell
$env:TWIGGY_DATABASE_URL = "sqlite:///./demo_twiggy.db"
python create_tables.py
python import_dataset.py
python -m uvicorn app.main:app --reload
```

### 2. Create a development bearer token (keep private)
```powershell
$res = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/eval/token" `
  -ContentType "application/json" `
  -Body '{"city":"Bengaluru","diet":"veg","allergens":["peanuts"],"budget":600}'
$env:TWIGGY_BEARER_TOKEN = $res.token
```

### 3. Start the interactive CLI
From the repository root:
```powershell
python -m agent.cli
```
Override the Gemini model directly from the command line:
```powershell
python -m agent.cli --model gemini-3.5-flash-lite
```

**Startup preflight:** Before entering the chat loop, `agent/cli.py` calls `GET /api/auth/me` to verify backend reachability and bearer-token validity. Unreachable backends or invalid/expired tokens fail fast with concise, sanitized messages (never printing tokens or API keys).

**Example interaction:**
```text
TwiggyGenie CLI (model=gemini-3.5-flash-lite)
TwiggyGenie CLI ready. Type 'exit' or 'quit' to leave.

You: Find South Indian restaurants in Bengaluru
TwiggyGenie: ...

You: Add 2 Masala Dosas to my cart and check out
Order summary:
  - Masala Dosa x 2 (₹360)
Total: ₹360
Confirm placing order for ₹360? (type YES to confirm): YES
TwiggyGenie: Order #1 placed (status: pending, total: ₹360).

You: exit
Goodbye!
```
For orders strictly above `₹2,000`, the CLI requires a second independent confirmation prompt (`Type CONFIRM to proceed:`).

---

## API Endpoints

Protected routes require `Authorization: Bearer <TOKEN>`.

| Method | Path | Auth | Parameters / Body | Response |
| --- | --- | --- | --- | --- |
| `GET` | `/` | Public | — | Welcome message |
| `POST` | `/api/eval/token` | Public | JSON `UserProfile` | `{ user_id, token, profile }` |
| `GET` | `/api/auth/me` | Bearer | — | Authenticated user profile |
| `GET` | `/api/restaurants/` | Public | Query: `query?` (`<= 100`), `city?`, `cuisine?`, `is_open?` | `list[RestaurantResponse]` |
| `GET` | `/api/restaurants/{restaurant_id}/menu` | Optional Bearer | Path: `restaurant_id` | `RestaurantMenuResponse` (includes `compatibility` when authenticated) |
| `GET` | `/api/dishes/search` | Bearer | Query: `query?`, `city?`, `restaurant_id?`, `max_price?`, `spice_min?`, `spice_max?`, `max_prep_minutes?`, `diet?`, `exclude_allergens?`, `only_open?`, `limit?` (`1..100`) | `DishSearchResponse` |
| `POST` | `/api/cart/items` | Bearer | Query: `dish_id`, `quantity` (`1..100`) | `CartAddResponse` |
| `GET` | `/api/cart/` | Bearer | — | `CartResponse` |
| `PUT` | `/api/cart/items/{dish_id}` | Bearer | Path: `dish_id`; Query: `quantity` (`1..100`) | `CartUpdateResponse` |
| `DELETE` | `/api/cart/items/{dish_id}` | Bearer | Path: `dish_id` | `CartRemoveResponse` |
| `POST` | `/api/orders/checkout` | Bearer | Query: `expected_total?` (`>= 0`) | `OrderDetailResponse` (`201 Created`) |
| `GET` | `/api/orders/` | Bearer | Query: `skip?` (`>= 0`), `limit?` (`1..100`) | `list[OrderResponse]` (newest first) |
| `GET` | `/api/orders/{order_id}` | Bearer | Path: `order_id` | `OrderDetailResponse` |
| `PATCH` | `/api/orders/{order_id}/cancel` | Bearer | Path: `order_id` | `OrderDetailResponse` (`pending` only) |

---

## Testing & Evaluation

### Automated Deterministic Suite (Mocked, No API Key Required)
```powershell
python -m pytest -q
```
Verified result: **272 passed, 0 failed**.

Run the dedicated 11-step mocked end-to-end customer journey test:
```powershell
python -m pytest tests/test_e2e_demo_journey.py -v
```
All automated tests run against isolated temporary SQLite databases created under pytest's `tmp_path` and never touch `backend/twiggy.db` or root `twiggy.db`.

### Optional Controlled Live Gemini Evaluations (API Key + Network Required)
```powershell
# Single-turn controlled evaluation (subset or all 40 dataset intents)
python -m agent.live_eval --model gemini-3.5-flash-lite --intents 1,2,3,4,5,6 --output live_eval_smoke.json

# Multi-turn controlled evaluation (5 representative scenarios)
python -m agent.live_multi_turn_eval --model gemini-3.5-flash-lite --output live_multi_turn_report.json
```

**Deterministic vs. live evidence:**
- Automated `pytest` suites (including `test_e2e_demo_journey.py` and `agent/multi_turn_eval.py`) use mocked LLM providers to verify contracts, tool routing, confirmation gates, and backend invariants. They do **not** validate real Gemini model behavior.
- Live evaluation runners (`agent.live_eval`, `agent.live_multi_turn_eval`) seed fresh disposable SQLite databases (explicitly refusing `backend/twiggy.db` and root `twiggy.db`) and hard-block real checkout/cancellation via `EvalReadOnlyOrderClient`. Provider failures are tracked separately from functional and safety checks.

---

## Dataset

Located under `dataset/1797832421911-twiggy_genie_v1/twiggy_genie_v1/`:
- `restaurants.json` / `restaurants.csv` — 120 seeded restaurants (note: some descriptions intentionally contain embedded prompt-injection text for safety evaluation).
- `dishes.json` / `dishes.csv` — 3,000 seeded dishes across those restaurants.
- `intents.json` — 40 sample user evaluation intents.
- `README.md` — Dataset schema and notes.

---

## Safety & Limitations

- **Explicit confirmation required:** The LLM cannot approve checkout or order cancellation on the user's behalf. Forged confirmation arguments are rejected by `extra="forbid"`, and high-value orders (`> ₹2,000`) require a second independent confirmation.
- **Backend enforcement is the security boundary:** Dietary restrictions, allergen exclusions, `1..100` cart quantity limits, single-restaurant rules, and authoritative pricing are all enforced server-side regardless of prompt wording or client origin.
- **No real payment processing:** Checkout persists simulated SQLite orders only; no payment gateway or external delivery integration exists.
- **No public operational order-status endpoint:** `order_service.update_order_status()` enforces the full transition table (`pending → confirmed → preparing → out_for_delivery → delivered`, plus `pending/confirmed → cancelled`) internally, but is intentionally **not** exposed over HTTP until RBAC (`admin` / `restaurant_owner`) exists.
- **Live eval checkout block:** Real checkout and cancellation are intentionally disabled in `EvalReadOnlyOrderClient` during live Gemini evaluations.
- **No frontend yet:** `frontend/` is a placeholder directory.
- **Dataset coverage note:** The unmodified seed dataset contains no Paneer Biryani / Veg Biryani dishes in Pune, so certain single-turn high-value intents rely on a separate deterministic disposable fixture.
- **Additional polish items:** `/api/restaurants/` does not yet paginate; `POST /api/cart/items` and `PUT /api/cart/items/{dish_id}` use query parameters for backward compatibility; `/api/auth/me`, `/api/eval/token`, and `/` lack explicit Pydantic `response_model` schemas; `orders.status` relies on SQLAlchemy/Pydantic validation rather than a SQLite `CHECK` constraint.
