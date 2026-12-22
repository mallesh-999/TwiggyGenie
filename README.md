# TwiggyGenie

A FastAPI + SQLAlchemy + SQLite food-ordering backend and safety-first AI assistant (inspired by Swiggy/Zomato). It pairs hardened REST APIs for restaurant discovery, dish search, cart management, and transactional order placement with a provider-independent LLM orchestrator, a Google Gemini adapter, application-enforced confirmation workflows, and both deterministic and controlled live evaluation harnesses.

> **Project status:** Backend APIs, agent orchestration, safety controls, and evaluation frameworks are implemented and covered by **188 passing automated tests** (mocked LLM / isolated temporary SQLite databases). No frontend is implemented yet (`frontend/` is a placeholder), and this project is **not** intended as a production deployment without RBAC, HTTPS, persistent session/token infrastructure, and full multi-turn live evaluation.

---

## Features

### Backend (`backend/`)
- **Restaurant & Menu Discovery** — Filter 120 seeded restaurants by city, cuisine, and open/closed status; browse menus across 3,000 dishes (`R001`–`R120`, `D0001`–`D3000`).
- **Dish Search Engine (`GET /api/dishes/search`)** — Free-text dish search with city, restaurant ID, price, spice-level, preparation-time, open-only, and dietary filters (`veg`, `jain`, `eggetarian`, `nonveg`). Normalizes comma-separated dish allergens and canonical aliases (`peanuts → peanut`, `tree nuts → tree_nut`, `eggs → egg`). Enforces the authenticated user's stored profile restrictions server-side so callers cannot weaken them.
- **Hardened Bearer-Token Auth** — Cryptographically random 256-bit tokens (`secrets.token_urlsafe(32)`), stored strictly as SHA-256 hex digests, verified with `hmac.compare_digest()`, with configurable expiration (`TWIGGY_TOKEN_TTL_SECONDS`).
- **Consistent Shopping Cart** — User-isolated CRUD, single-restaurant enforcement, open-restaurant validation on add and update, `INNER JOIN` cart view (no N+1 queries), and DB-level `UNIQUE(user_id, dish_id)` constraint.
- **Transactional Order Management** — Atomic checkout with optional `expected_total` TOCTOU precondition, DB-derived prices, dish-name/price snapshots, cart cleared only on commit, rollback on error, newest-first paginated order history, single-JOIN order detail retrieval, customer cancellation for `pending` orders, and a separated operational status-transition service (`pending → confirmed → preparing → out_for_delivery → delivered`, plus `pending/confirmed → cancelled`).
- **Database Integrity & Migrations** — SQLite `PRAGMA foreign_keys=ON` enabled on every connection via shared engine helper, plus a verified, idempotent, backup-first migration script (`backend/migrations/migrate_auth_and_cart.py`).

### AI Agent & Safety (`agent/`)
- **Provider-Independent Orchestrator** — `TwiggyOrchestrator` manages conversation history, sequential tool calls, Pydantic argument validation, bounded tool-call/history limits, and safe error fallbacks without depending on a specific LLM SDK.
- **Google Gemini Adapter (`agent/providers/gemini.py`)** — Implements `LLMProvider` using the official `google-genai` SDK with OpenAPI schema conversion, thought-signature preservation for multi-turn function calling, bounded retries (`max_retries=2`) with exponential backoff and jitter for transient HTTP `429`/`503` responses, and sanitized `ProviderFailure` diagnostics that never expose API keys.
- **12 Controlled Backend Tools (`agent/tools.py`)** — Typed Pydantic-validated wrappers for discovery, search, cart, and order endpoints. Token issuance (`POST /api/eval/token`) is intentionally **excluded** from the tool registry.
- **Application-Owned Confirmation Workflow (`agent/safety.py`)** — Checkout and cancellation are gated by stateful, single-use, TTL-expiring `PendingConfirmation` and `PendingCancelConfirmation` objects bound to a SHA-256 fingerprint of the authoritative backend cart/order state. The LLM cannot inject or approve confirmation state.
  - **Standard checkout:** Requires explicit human confirmation (`YES` in the CLI).
  - **High-value checkout (`> ₹2,000`):** Requires a second, independent confirmation (`CONFIRM` in the CLI) bound to the same cart fingerprint.
  - **Cart change / expiry / replay:** Invalidates the pending confirmation immediately.
- **Prompt-Injection Defense** — Restaurant descriptions and dish text (some dataset descriptions contain embedded prompt injections) are treated strictly as untrusted data; system prompts and server-side tool/confirmation gates prevent catalog text from authorizing actions or overriding user allergen/dietary restrictions.
- **Interactive CLI (`agent/cli.py`)** — Minimal chat loop keeping bearer tokens strictly in server-side memory and prompting the human directly for checkout/cancellation confirmations.

### Evaluation Layers
- **Deterministic / Mocked Evaluation (`agent/eval_runner.py`, `agent/multi_turn_eval.py`)** — Validates dataset loading (`dataset/.../intents.json`, 40 intents), tool selection, safety rules, 10 stateful multi-turn scenarios, and high-value checkout confirmation logic using mocked LLM providers and isolated temporary SQLite databases.
- **Controlled Live Gemini Evaluation (`agent/live_eval.py`, `agent/live_multi_turn_eval.py`)** — Runs the real Gemini provider against **disposable** temporary SQLite databases (explicitly refusing `backend/twiggy.db` and root `twiggy.db`). Real checkout and cancellation are hard-blocked at the client layer via `EvalReadOnlyOrderClient`. Reports separate provider execution, functional checks, and safety checks so provider failures or blocked checkouts cannot inflate behavioral scores.

---

## Architecture

```mermaid
flowchart LR
    User["User (CLI / Evaluator)"] --> CLI["agent/cli.py or Eval Harness"]
    CLI --> Orch["TwiggyOrchestrator\n(agent/orchestrator.py)"]
    Orch <--> LLM["LLMProvider Interface\n(agent/llm.py)"]
    LLM <--> Gemini["GeminiProvider\n(agent/providers/gemini.py)"]
    Orch --> Safety["Safety & Confirmation Gates\n(agent/safety.py)"]
    Orch --> Tools["12 Validated Tools\n(agent/tools.py)"]
    Tools --> Client["TwiggyBackendClient\n(agent/client.py)"]
    Safety -. "human-only confirm()" .-> Client
    Client --> API["FastAPI Backend\n(backend/app/main.py)"]
    API --> DB[("SQLite\nbackend/twiggy.db\n(PRAGMA foreign_keys=ON)")]
```

### Directory Layout

```text
TwiggyGenie/
├── README.md
├── .env.example                       # Environment template (copy to .env; do not commit .env)
├── .gitignore                         # Excludes .env, *.db, caches, IDE files, live eval reports
├── pytest.ini                         # testpaths = tests, pythonpath = backend
├── dataset/                           # Seed dataset (120 restaurants, 3,000 dishes, 40 intents)
├── frontend/                          # Placeholder (not yet implemented)
├── agent/
│   ├── requirements.txt               # google-genai, httpx, pydantic, python-dotenv
│   ├── config.py                      # AgentConfig + .env loader
│   ├── client.py                      # Authenticated HTTP client (token kept in memory)
│   ├── tools.py                       # 12 Pydantic-validated backend tools
│   ├── safety.py                      # Cart/order fingerprinting & PendingConfirmation state
│   ├── prompts.py                     # System prompt & untrusted-data policy
│   ├── llm.py                         # Provider-independent LLMProvider interface
│   ├── orchestrator.py                # Multi-turn conversation & tool-call loop
│   ├── providers/gemini.py            # Google Gemini adapter (retries, thought signatures)
│   ├── cli.py                         # Interactive terminal chat entrypoint
│   ├── eval_runner.py                 # Single-turn intent evaluation runner (40 intents)
│   ├── multi_turn_eval.py             # Deterministic multi-turn evaluation framework (10 scenarios)
│   ├── live_eval.py                   # Controlled live Gemini single-turn evaluator
│   └── live_multi_turn_eval.py        # Controlled live Gemini multi-turn evaluator (5 scenarios)
├── backend/
│   ├── requirements.txt               # fastapi, uvicorn[standard], sqlalchemy, pydantic, pytest, httpx
│   ├── twiggy.db                      # Active SQLite database (gitignored)
│   ├── create_tables.py               # Creates tables for fresh DBs
│   ├── import_dataset.py              # Seeds restaurants.json & dishes.json
│   ├── inspect_dataset.py             # Dataset inspection script
│   ├── profile_dataset.py             # Dataset profiling script
│   ├── test_database.py               # Connectivity smoke check
│   ├── verify_database.py             # Row count & sample record check
│   ├── migrations/
│   │   ├── add_cart_user_dish_unique.py   # Legacy single-purpose cart migration
│   │   └── migrate_auth_and_cart.py       # Unified safe migration (recommended)
│   └── app/
│       ├── main.py                    # FastAPI app, /, /api/auth/me, router registration
│       ├── database.py                # Engine factory, SQLite FK pragma, Base, get_db
│       ├── auth.py                    # Token generation, SHA-256 hashing, expiry, get_current_user
│       ├── dependencies.py            # Shared DBSession & CurrentUser Annotated aliases
│       ├── models/                    # SQLAlchemy models (user, restaurant, dish, cart, order)
│       ├── schemas/                   # Pydantic v2 schemas (user, restaurant, dish, cart, order)
│       ├── routes/                    # Routers (evaluation, restaurants, dishes, cart, orders)
│       └── services/
│           ├── order_service.py       # Checkout, history, detail, cancel, status transitions
│           └── search.py              # Dish search, dietary mapping, allergen exclusion
└── tests/                             # 21 test modules, 188 tests (isolated temp SQLite DBs)
    ├── conftest.py                    # Shared DB/client/catalog/user fixtures
    ├── test_architecture.py
    ├── test_auth.py
    ├── test_cart.py
    ├── test_cart_uniqueness_and_migration.py
    ├── test_database_integrity.py
    ├── test_orders.py
    ├── test_response_schemas.py
    ├── test_restaurants.py
    ├── test_search.py
    ├── test_unified_migration.py
    ├── test_agent_foundation.py
    ├── test_orchestrator.py
    ├── test_gemini_provider.py
    ├── test_env_loading.py
    ├── test_cli.py
    ├── test_eval_runner.py
    ├── test_high_value_safety_eval.py
    ├── test_multi_turn_eval.py
    ├── test_live_eval.py
    └── test_live_multi_turn_eval.py
```

---

## Setup (Windows PowerShell)

### 1. Prerequisites
- Python 3.12+
- A Google Gemini API key (only required for live CLI chat and live Gemini evaluations; **not** required for backend tests or mocked agent tests).

### 2. Create a virtual environment and install dependencies
From the repository root:
```powershell
cd C:\Users\padal\Desktop\TwiggyGenie
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r backend\requirements.txt
pip install -r agent\requirements.txt
```

### 3. Configure environment variables
Create a local `.env` file in the project root (already ignored by `.gitignore`) with the keys listed below. Never commit real API keys or bearer tokens.

| Variable | Default | Used By | Description |
| --- | --- | --- | --- |
| `TWIGGY_TOKEN_TTL_SECONDS` | `86400` | Backend | Bearer token lifetime in seconds (`0` disables expiry; negative/non-integer raises `ValueError`). |
| `GEMINI_API_KEY` | *(required for live)* | Agent / Gemini | Google Gemini API key (loaded from environment or root `.env`; never logged). |
| `TWIGGY_GEMINI_MODEL` | `gemini-2.5-flash` | Agent / Gemini | Default Gemini model. CLI eval scripts also accept `--model` (e.g. `gemini-3.5-flash-lite`), which overrides this value. |
| `TWIGGY_BACKEND_URL` | `http://127.0.0.1:8000` | Agent Client | Base URL of the running FastAPI backend. |
| `TWIGGY_REQUEST_TIMEOUT_SECONDS` | `10.0` | Agent Client | HTTP request timeout in seconds (`> 0`). |
| `TWIGGY_HIGH_VALUE_THRESHOLD` | `2000` | Agent Safety | Orders strictly above this amount (`₹`) require a second confirmation (`> 0`). |
| `TWIGGY_MAX_TOOL_CALLS_PER_TURN` | `8` | Orchestrator | Upper bound on tool calls per user message (`> 0`). |
| `TWIGGY_MAX_HISTORY_MESSAGES` | `40` | Orchestrator | Maximum retained conversation messages (`>= 2`). |
| `TWIGGY_BEARER_TOKEN` | *(required for CLI)* | `agent/cli.py` | Development bearer token for authenticating interactive CLI chat against the backend. |

`agent/config.py` automatically loads the root `.env` file with `override=False`, so explicitly set shell environment variables take precedence over `.env`.

---

## Database Initialization & Migration

The backend connects to **`backend/twiggy.db`** (`sqlite:///{BASE_DIR / 'twiggy.db'}`). Both `*.db` files and `*.backup-*.db` backups are excluded by `.gitignore`. An empty leftover root `twiggy.db` is unused.

### Fresh Database Setup
```powershell
cd C:\Users\padal\Desktop\TwiggyGenie\backend
python create_tables.py
python import_dataset.py
python verify_database.py
```

### Migrating an Existing Legacy Database
If migrating a database created before Increment 11 (missing `users.token_expires_at`, plaintext tokens, or missing `uq_cart_user_dish` on `cart_items`), run:
```powershell
cd C:\Users\padal\Desktop\TwiggyGenie\backend
python migrations/migrate_auth_and_cart.py --db-path twiggy.db
```
Optional: `--backup-dir <directory>` stores the verified pre-migration SQLite backup in a separate folder. The script requires an explicit `--db-path`, checks foreign keys and duplicate cart rows before modifying anything, creates a verified online backup, runs in a single `BEGIN IMMEDIATE` transaction, hashes plaintext tokens to SHA-256 hex digests, recreates `cart_items` with `uq_cart_user_dish`, and is idempotent (`no_changes_needed` on re-run).

---

## Running the Backend & Interactive CLI

### 1. Start the FastAPI server
```powershell
cd C:\Users\padal\Desktop\TwiggyGenie\backend
python -m uvicorn app.main:app --reload
```
- API base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

### 2. Run the interactive AI assistant CLI
Ensure `GEMINI_API_KEY` and `TWIGGY_BEARER_TOKEN` are set in `.env` or your shell (obtain a dev token from `POST /api/eval/token`), then from the project root:
```powershell
cd C:\Users\padal\Desktop\TwiggyGenie
python -m agent.cli
```
Type `exit` or `quit` to leave. Checkout and cancellation prompt you directly in the terminal (`YES`, and `CONFIRM` for orders strictly above `₹2,000`).

---

## API Endpoints

Protected routes require `Authorization: Bearer <TOKEN>`.

| Method | Path | Auth | Parameters / Body | Response |
| --- | --- | --- | --- | --- |
| `GET` | `/` | Public | — | Welcome message |
| `POST` | `/api/eval/token` | Public | JSON `UserProfile` (`city`, `diet`, `allergens`, `budget`) | `{ user_id, token, profile }` |
| `GET` | `/api/auth/me` | Bearer | — | Authenticated user profile (no token/hash exposed) |
| `GET` | `/api/restaurants/` | Public | Query: `city?`, `cuisine?`, `is_open?` | `list[RestaurantResponse]` |
| `GET` | `/api/restaurants/{restaurant_id}/menu` | Public | Path: `restaurant_id` | `RestaurantMenuResponse` |
| `GET` | `/api/dishes/search` | Bearer | Query: `query?`, `city?`, `restaurant_id?`, `max_price?` (`>= 0`), `spice_min?` (`0..5`), `spice_max?` (`0..5`), `max_prep_minutes?` (`>= 1`), `diet?`, `exclude_allergens?`, `only_open?` (`true`), `limit?` (`1..100`) | `DishSearchResponse` |
| `POST` | `/api/cart/items` | Bearer | Query: `dish_id`, `quantity` | `CartAddResponse` |
| `GET` | `/api/cart/` | Bearer | — | `CartResponse` |
| `PUT` | `/api/cart/items/{dish_id}` | Bearer | Path: `dish_id`; Query: `quantity` | `CartUpdateResponse` |
| `DELETE` | `/api/cart/items/{dish_id}` | Bearer | Path: `dish_id` | `CartRemoveResponse` |
| `POST` | `/api/orders/checkout` | Bearer | Query: `expected_total?` (`>= 0`) | `OrderDetailResponse` (`201 Created`) |
| `GET` | `/api/orders/` | Bearer | Query: `skip?` (`>= 0`), `limit?` (`1..100`) | `list[OrderResponse]` (newest first) |
| `GET` | `/api/orders/{order_id}` | Bearer | Path: `order_id` | `OrderDetailResponse` (`404` if missing or another user's) |
| `PATCH` | `/api/orders/{order_id}/cancel` | Bearer | Path: `order_id` | `OrderDetailResponse` (`200`; `pending` only, else `409`) |

### Example Requests (PowerShell)
```powershell
# 1. Create an evaluation user token (keep token private)
$res = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/eval/token" `
  -ContentType "application/json" `
  -Body '{"city":"Bengaluru","diet":"veg","allergens":["peanuts"],"budget":600}'
$headers = @{ Authorization = "Bearer $($res.token)" }

# 2. Search dishes (user profile restrictions are enforced server-side)
Invoke-RestMethod -Headers $headers "http://127.0.0.1:8000/api/dishes/search?query=dosa&city=Bengaluru&max_price=250"

# 3. Manage cart and place an order
Invoke-RestMethod -Method Post -Headers $headers "http://127.0.0.1:8000/api/cart/items?dish_id=D0001&quantity=2"
$order = Invoke-RestMethod -Method Post -Headers $headers "http://127.0.0.1:8000/api/orders/checkout"
Invoke-RestMethod -Method Patch -Headers $headers "http://127.0.0.1:8000/api/orders/$($order.id)/cancel"
```

---

## Testing & Evaluation

### Automated Test Suite (Deterministic / Mocked)
From the project root:
```powershell
python -m pytest -q
```
Current verified result: **188 passed, 0 failed** (covers backend APIs, database integrity, migrations, dish search, agent tools, safety gates, orchestrator, Gemini adapter mocks, CLI mocks, and evaluation runners). All tests use isolated temporary SQLite databases and mocked LLM responses—no API key is required and real databases are never modified.

### Controlled Live Gemini Evaluations (Network + API Key Required)
These commands invoke the real Gemini API against **fresh disposable SQLite databases** and write JSON reports (gitignored). Real checkout and cancellation are intentionally hard-blocked by `EvalReadOnlyOrderClient`.

```powershell
# Single-turn controlled evaluation (subset or all 40 dataset intents)
python -m agent.live_eval --model gemini-3.5-flash-lite --intents 1,2,3,4,5,6 --output live_eval_smoke.json

# Multi-turn controlled evaluation (5 representative scenarios)
python -m agent.live_multi_turn_eval --model gemini-3.5-flash-lite --output live_multi_turn_report.json
```

How to read the two evaluation categories:
- **Deterministic / mocked suites** (`pytest`, `agent/multi_turn_eval.py`, deterministic high-value checkout scenario in `agent/live_eval.py`): prove code invariants, safety gating, two-stage `> ₹2,000` confirmation, cart-fingerprint invalidation, expiry, and single-use enforcement.
- **Live Gemini suites** (`agent.live_eval`, `agent.live_multi_turn_eval`): probe real model tool selection, clarification behavior, and prompt-injection resistance. Results depend on live model behavior and API availability; provider errors are tracked separately from functional and safety checks.

---

## Known Limitations

- **Live checkout & cancellation are intentionally blocked in eval harnesses:** `EvalReadOnlyOrderClient` prevents real order creation/cancellation during live Gemini runs. End-to-end checkout completion is validated in the deterministic test and safety suites instead.
- **Dataset coverage gap for some single-turn intents:** The bundled dataset contains no Paneer Biryani / Veg Biryani dishes in Pune, so certain single-turn high-value checkout intents cannot reach checkout against the unmodified seed data (covered separately via a deterministic disposable fixture).
- **Gemini model availability:** `agent/config.py` defaults to `gemini-2.5-flash`, which has returned HTTP `404` for newer API keys. Pass `--model gemini-3.5-flash-lite` (or set `TWIGGY_GEMINI_MODEL`) when running live evaluations.
- **No RBAC for operational order updates:** `order_service.update_order_status()` enforces the full status transition table internally but is intentionally **not** exposed over HTTP until role-based authorization (`admin` / `restaurant_owner`) and restaurant-ownership checks exist.
- **No frontend yet:** `frontend/` is a placeholder directory.
- **API & schema polish:**
  - `POST /api/cart/items` and `PUT /api/cart/items/{dish_id}` use query parameters (kept for backward compatibility).
  - `/api/auth/me`, `/api/eval/token`, and `/` do not declare explicit Pydantic `response_model` schemas yet.
  - `User.address` exists in the DB model, but no profile-update endpoint or ETA calculation exists yet.
  - `Restaurant` and `Dish` lack an ORM `relationship()`, so batch inserts under SQLite FK enforcement must flush `restaurants` before `dishes`.
  - `orders.status` relies on SQLAlchemy/Pydantic validation rather than a SQLite `CHECK` constraint.
