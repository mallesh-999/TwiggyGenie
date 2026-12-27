# TwiggyGenie

An **agentic food-ordering assistant** built with **FastAPI**, **SQLAlchemy**, **Pydantic v2**, and **Google Gemini** (`gemini-3.5-flash-lite`). TwiggyGenie pairs natural-language multi-turn tool calling with strict **server-side dietary/allergen enforcement**, **untrusted-data isolation**, **single-use cart-bound confirmation gates**, and **serverless-safe persistent chat sessions**.

> **Simulated Demo Disclosure:** All orders placed through TwiggyGenie are **simulated demo records** persisted in the database. No real payment gateway, financial transaction, or physical delivery service is integrated.

---

## Status & Live Links

| Resource | URL |
| --- | --- |
| **Live Web Demo** | https://twiggygenie-nu.vercel.app/demo |
| **API Root** | https://twiggygenie-nu.vercel.app/ |
| **Interactive Swagger Docs** | https://twiggygenie-nu.vercel.app/docs |
| **GitHub Repository** | https://github.com/mallesh-999/TwiggyGenie |

- `GET /` returns a welcome JSON response: `{"message": "Welcome to Twiggy Genie API!"}`.
- The interactive browser demo interface is served at **`/demo`** from `frontend/index.html`.
- Production hosting runs on **Vercel** (`Python 3.12`) backed by managed **Supabase PostgreSQL**. Local development continues to work seamlessly with **SQLite**.

---

## Key Capabilities

- **Restaurant Discovery & Name Search** — Filter by case-insensitive partial restaurant name (`query`, max 100 chars), `city`, `cuisine`, and `is_open` with deterministic ordering (`rating DESC, name ASC, id ASC`).
- **Authenticated Menu Compatibility** — `GET /api/restaurants/{restaurant_id}/menu` returns structured per-dish `compatibility` metadata (`is_compatible`, `diet_compatible`, `allergen_compatible`, `allergen_metadata_status`, `conflicting_allergens`, `reasons`) when authenticated.
- **Server-Side Dietary & Allergen Enforcement** — User profiles store `city`, `diet` (`veg`, `jain`, `eggetarian`, `nonveg`), `allergens`, and `budget`. Both `GET /api/dishes/search` and `POST /api/cart/items` enforce stored restrictions server-side — even if the LLM or an API client bypasses prompts.
- **User-Isolated Cart & Transactional Checkout** — Single-restaurant cart enforcement, open-restaurant checks, `1..100` quantity bounds on tool schemas and API routes (including cumulative `POST` increments), `UNIQUE(user_id, dish_id)`, and atomic checkout with optional `expected_total` precondition and price/name snapshots.
- **Application-Owned Confirmation Gates** — Checkout and cancellation require explicit human confirmation bound to `user_id` and (for checkout) a SHA-256 cart fingerprint. Orders **strictly above ₹2,000** require an independent **second confirmation**.
- **Prompt-Injection Resistance** — Untrusted database text across restaurant, menu, dish, cart, and order responses is wrapped in explicit untrusted-data envelopes, and pinned profile values are framed strictly as untrusted JSON data.
- **Hardened Token Authentication** — Cryptographically random bearer tokens stored solely as SHA-256 hashes, verified via `hmac.compare_digest()`, with configurable UTC expiration (`TWIGGY_TOKEN_TTL_SECONDS`).
- **Serverless-Safe Persistent Web Sessions** — The `agent_sessions` table persists bounded conversation history, allowlisted profile context, and pending checkout/cancellation confirmations keyed strictly by authenticated `user_id`.
- **Interactive Web Demo & CLI** — A browser UI at `/demo` for session setup, natural-language chat, quick-prompt chips (find restaurants, safe dishes, view cart, order history), live cart summary, and explicit confirmation buttons — plus a local interactive CLI (`agent/cli.py`).

---

## Architecture Overview

TwiggyGenie keeps conversational orchestration separate from authoritative policy enforcement. The LLM proposes structured tool calls; the FastAPI backend owns all catalog queries, dietary/allergen checks, cart math, transactions, and confirmation verification.

```mermaid
flowchart TD
    UI["Web Demo (/demo) or CLI (agent/cli.py)"] -->|"HTTPS + Bearer Token"| API["FastAPI App (backend/app/main.py)"]
    API -->|"POST /api/chat, /confirm, /cancel-confirm"| ORCH["TwiggyOrchestrator (agent/orchestrator.py)"]
    ORCH <-->|"Persist/restore by user_id"| SESS["agent_sessions Table"]
    ORCH <-->|"Abstract LLMProvider"| GEM["GeminiProvider (gemini-3.5-flash-lite)"]
    ORCH -->|"Validate (extra=forbid) & wrap untrusted data"| TOOLS["12 Controlled Tools (agent/tools.py)"]
    TOOLS -->|"PendingConfirmation / PendingCancelConfirmation"| SAFETY["Safety Policy (agent/safety.py)"]
    TOOLS -->|"TwiggyBackendClient (in-memory token)"| ROUTES["REST Routes (restaurants, dishes, cart, orders)"]
    ROUTES -->|"Auth, diet/allergen, cart & tx checks"| DB[("SQLite (local) / Supabase PostgreSQL (prod)")]
```

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Backend API** | Python 3.12+, FastAPI, Uvicorn, Pydantic v2 |
| **Persistence & ORM** | SQLAlchemy (`NullPool` + `prepare_threshold=None` for PostgreSQL; `PRAGMA foreign_keys=ON` for SQLite), `psycopg[binary]` v3 |
| **Agent & LLM** | Google Gen AI SDK (`google-genai`), `gemini-3.5-flash-lite` (default), `httpx`, `python-dotenv`, provider-independent `LLMProvider` |
| **Frontend** | Vanilla HTML/CSS/JS single-page interface (`frontend/index.html`) |
| **Deployment** | Vercel Python runtime (`api/index.py`, `vercel.json`) + Supabase PostgreSQL |
| **Testing & Eval** | `pytest`, FastAPI `TestClient`, isolated temporary SQLite DBs, mocked providers, controlled live Gemini eval runners |

---

## Main Repository Structure

```text
TwiggyGenie/
├── api/
│   └── index.py                     # Vercel serverless ASGI entrypoint exporting FastAPI app
├── agent/
│   ├── cli.py                       # Interactive CLI chat with preflight & confirmation prompts
│   ├── client.py                    # Authenticated HTTP client (token kept strictly in memory)
│   ├── config.py                    # Environment-driven AgentConfig + .env loader
│   ├── eval_runner.py               # Single-turn evaluation runner (40 intents)
│   ├── live_eval.py                 # Controlled live Gemini evaluation harness
│   ├── live_multi_turn_eval.py      # Controlled live multi-turn Gemini evaluation harness
│   ├── llm.py                       # Provider-independent LLM interface & data models
│   ├── multi_turn_eval.py           # Deterministic multi-turn evaluation framework
│   ├── orchestrator.py              # History grouping, profile pinning & tool-call loop
│   ├── prompts.py                   # System prompt & untrusted-data framing instructions
│   ├── safety.py                    # Fingerprinting, PendingConfirmation & cancel guards
│   ├── tools.py                     # 12 strict Pydantic-validated backend tools
│   └── providers/
│       └── gemini.py                # Google Gemini adapter (schemas, retries, redaction)
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, /api/auth/me, /demo, and router registration
│   │   ├── auth.py                  # Token generation, SHA-256 hashing & TTL verification
│   │   ├── database.py              # DB URL normalization, engine pooling & session factory
│   │   ├── dependencies.py          # Auth & database FastAPI dependencies
│   │   ├── models/                  # user, restaurant, dish, cart, order, agent_session
│   │   ├── routes/                  # restaurants, dishes, cart, orders, evaluation, chat
│   │   ├── schemas/                 # Pydantic v2 request/response schemas
│   │   └── services/                # search, order_service, session_service
│   ├── create_tables.py             # Schema initializer (Base.metadata.create_all)
│   └── import_dataset.py            # Dataset importer with dual-table safety guard
├── dataset/                         # 120 restaurants, 3,000 dishes, 40 eval intents
├── frontend/
│   └── index.html                   # Single-page demo UI served at GET /demo
├── tests/                           # 28 pytest modules (unit, API, safety, E2E, eval)
├── .env.example                     # Safe environment variable template
├── pytest.ini                       # Pytest configuration (testpaths=tests, pythonpath=backend)
├── requirements.txt                 # Root deployment dependencies for Vercel
├── vercel.json                      # Vercel function config (maxDuration: 60, includeFiles)
├── DEMO.md                          # Guided 5–7 minute demo walkthrough
├── PRESENTATION.md                  # Technical pitch, slide notes & evaluator Q&A
└── SUBMISSION.md                    # Concise project submission summary
```

---

## Local Setup (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/mallesh-999/TwiggyGenie.git
cd TwiggyGenie

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy the environment template (never commit .env)
Copy-Item .env.example .env
```

Add your Gemini API key to `.env` before running the live CLI or chat endpoint.

---

## Environment Variables

Placeholders only — never commit real keys, tokens, or connection URLs.

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required for live LLM)* | Google Gemini API key read by `GeminiProvider`. |
| `TWIGGY_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model identifier (overridable via CLI `--model`). |
| `TWIGGY_DATABASE_URL` | `sqlite:///backend/twiggy.db` | Optional database override. Supports SQLite paths and `postgres://` / `postgresql://` URLs (normalized to `postgresql+psycopg://`). |
| `TWIGGY_BACKEND_URL` | `http://127.0.0.1:8000` | Base URL used by `TwiggyBackendClient` in CLI/eval mode. |
| `TWIGGY_REQUEST_TIMEOUT_SECONDS` | `10.0` | HTTP request timeout for agent backend calls. |
| `TWIGGY_HIGH_VALUE_THRESHOLD` | `2000` | INR threshold strictly above which checkout requires a second confirmation. |
| `TWIGGY_MAX_TOOL_CALLS_PER_TURN` | `8` | Maximum tool calls permitted per assistant turn. |
| `TWIGGY_MAX_HISTORY_MESSAGES` | `40` | Bounded conversation history length retained across turns. |
| `TWIGGY_TOKEN_TTL_SECONDS` | `86400` | Bearer token lifetime in seconds (`0` disables expiration). |
| `TWIGGY_BEARER_TOKEN` | *(required for CLI)* | Development bearer token obtained from `POST /api/eval/token`. |

---

## Local Database Initialization

Use a **disposable temporary SQLite database** for demos and testing so local development data remains untouched:

```powershell
$demoDb = Join-Path $env:TEMP "twiggy_demo.db"
if (Test-Path $demoDb) { Remove-Item $demoDb -Force }
$env:TWIGGY_DATABASE_URL = "sqlite:///$demoDb"

cd backend
python create_tables.py
python import_dataset.py
cd ..
```

`backend/import_dataset.py` guards against duplicate or partial seeding:
- Imports all **120 restaurants** and **3,000 dishes** when both tables are empty.
- Safely skips when both tables are already populated.
- Aborts with a non-zero exit code if only one table contains rows or if an error occurs (with transaction rollback).

---

## Running Locally (Backend & CLI)

### Start the FastAPI backend
```powershell
cd backend
python -m uvicorn app.main:app --reload
```
Verify: `Invoke-RestMethod "http://127.0.0.1:8000/"` returns `{"message": "Welcome to Twiggy Genie API!"}`.

Swagger docs: `http://127.0.0.1:8000/docs` | Local web demo: `http://127.0.0.1:8000/demo`.

### Start the interactive CLI
In a second PowerShell terminal (with `.venv` activated):

```powershell
$res = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/eval/token" `
  -ContentType "application/json" `
  -Body '{"city":"Bengaluru","diet":"veg","allergens":["peanuts"],"budget":600}'
$env:TWIGGY_BEARER_TOKEN = $res.token

python -m agent.cli --model gemini-3.5-flash-lite
```

- Runs a startup preflight check (`GET /api/auth/me`) before entering the chat loop.
- Never prints or logs the bearer token.
- Displays an authoritative cart summary before checkout confirmation (exact `YES`, plus exact `CONFIRM` for orders strictly above ₹2,000).
- Type `exit` or `quit` to exit cleanly.

---

## Interactive Web Demo (`/demo`)

Open **https://twiggygenie-nu.vercel.app/demo** (or `http://127.0.0.1:8000/demo` locally):

1. **Start a Demo Session** — Choose city (`Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, or `Pune`), dietary preference (`veg`, `jain`, `eggetarian`, `nonveg`), allergens, and budget. Calls `POST /api/eval/token` and keeps the token in `sessionStorage` without displaying it.
2. **Chat with TwiggyGenie** — Send natural-language requests or click quick-prompt chips (**Find restaurants**, **Safe dishes**, **View cart**, **Order history**) connected to `POST /api/chat`.
3. **Inspect Live Cart** — The sidebar queries `GET /api/cart/` so item quantities, unit prices, subtotals, and totals always come from the backend.
4. **Confirm or Decline Explicitly** — Pending checkouts render explicit **Confirm Order (YES)**, **Second Confirm (CONFIRM — High-Value)** (when total > ₹2,000), and **Decline** buttons (`POST /api/chat/confirm`). Pending cancellations render **Confirm Cancellation** and **Keep Order** (`POST /api/chat/cancel-confirm`).

---

## API Endpoint Reference

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/` | No | Welcome JSON health response. |
| `GET` | `/demo` | No | Serves the interactive browser demo (`frontend/index.html`). |
| `POST` | `/api/eval/token` | No | Creates a demo/eval user profile and issues a bearer token (stored hashed). Excluded from LLM tools. |
| `GET` | `/api/auth/me` | Bearer | Returns the authenticated user's profile (`user_id`, `city`, `diet`, `allergens`, `budget`). |
| `GET` | `/api/restaurants/` | No | Search restaurants by `query`, `city`, `cuisine`, and `is_open` (`rating DESC, name ASC, id ASC`). |
| `GET` | `/api/restaurants/{restaurant_id}/menu` | Optional | Returns restaurant menu; includes structured `compatibility` metadata when authenticated. |
| `GET` | `/api/dishes/search` | Bearer | Dish search enforcing stored dietary/allergen restrictions, price, spice (`0..5`), prep time, and open status. |
| `POST` | `/api/cart/items` | Bearer | Add item to cart (`dish_id`, `quantity` `1..100` query params). Enforces open restaurant, single-restaurant rule, diet/allergens, and cumulative quantity limit. |
| `GET` | `/api/cart/` | Bearer | Returns authoritative cart items, `restaurant_id`, `total_items`, and `total_price`. |
| `PUT` | `/api/cart/items/{dish_id}` | Bearer | Updates item quantity (`quantity` `1..100` query param) after open-restaurant check. |
| `DELETE` | `/api/cart/items/{dish_id}` | Bearer | Removes an item from the authenticated user's cart. |
| `POST` | `/api/orders/checkout` | Bearer | Atomic transactional checkout (optional `expected_total` query param), revalidating diet/allergens and clearing cart on commit. Returns HTTP `201`. |
| `GET` | `/api/orders/` | Bearer | Paginated order history for the authenticated user (`skip`, `limit`). |
| `GET` | `/api/orders/{order_id}` | Bearer | Order detail with persisted item snapshots (ownership-checked). |
| `PATCH` | `/api/orders/{order_id}/cancel` | Bearer | Cancels a `pending` order owned by the authenticated user. |
| `POST` | `/api/chat` | Bearer | Runs one turn through `TwiggyOrchestrator`, persists state in `agent_sessions`, returns `reply`, `pending_checkout`, `pending_cancel`, `cart`, `provider_error`. |
| `POST` | `/api/chat/confirm` | Bearer | Executes checkout confirmation (`action`: `confirm_first`, `confirm_high_value`, or `decline`). Never invokes the LLM. |
| `POST` | `/api/chat/cancel-confirm` | Bearer | Executes cancellation confirmation (`action`: `confirm` or `decline`). Never invokes the LLM. |

---

## Agent Architecture & Tool-Calling Workflow

1. **Intent Handling (`agent/prompts.py`)** — Distinguishes vague requests (ask a clarifying question first), actionable requests (call search tools directly), and partially specified requests (avoid blocking on unnecessary optional slots).
2. **12 Controlled Tools (`agent/tools.py`)** — Every input schema uses `ConfigDict(extra="forbid")` to reject injected arguments:
   - *Safe read/cart tools:* `get_user_profile`, `search_restaurants`, `get_restaurant_menu`, `search_dishes`, `add_to_cart`, `view_cart`, `update_cart_item`, `remove_cart_item`, `list_orders`, `get_order_details`
   - *Confirmation-gated tools:* `place_order`, `cancel_order`
   - `POST /api/eval/token` is **never** exposed to the LLM.
3. **Profile Pinning & History Integrity (`agent/orchestrator.py`)** — Allowlisted, validated profile fields (`city`, `diet`, `allergens`, `budget`) are pinned independently of trimmed conversation history and unconditionally replaced or cleared on fresh `get_user_profile` responses. Assistant tool-call messages and tool responses are grouped atomically with strict 1:1 call-ID validation to prevent orphaned or unresolved calls.
4. **Gemini Provider Adapter (`agent/providers/gemini.py`)** — Translates Pydantic v2 JSON Schemas into Gemini OpenAPI schemas, preserves multi-turn thought signatures, assigns unique monotonic fallback call IDs, retries transient HTTP `429`/`503` responses with bounded exponential backoff + jitter, and sanitizes all provider errors.

---

## Security & Safety Design

| Threat | Mitigation |
| --- | --- |
| **Allergen / dietary bypass** | Enforced server-side in `GET /api/dishes/search`, `POST /api/cart/items`, and again inside the `checkout_cart()` transaction (`backend/app/services/order_service.py`). Missing/unknown metadata is not treated as safe. |
| **Forged checkout or cancellation** | Tool schemas use `extra="forbid"`, LLM tool execution never receives confirmation objects, and `POST /api/chat/confirm` / `/cancel-confirm` never invoke the LLM. |
| **Stale or replayed confirmation** | `PendingConfirmation` is single-use, TTL-expiring, and bound to `user_id` + SHA-256 fingerprint of authoritative cart (`user_id`, `restaurant_id`, sorted `dish_id`/`quantity`/`unit_price`, `total_price`). |
| **Accidental high-value orders** | Totals strictly above **₹2,000** require an independent second confirmation (`confirm_high_value` in API / exact `CONFIRM` in CLI) after initial confirmation. |
| **Unauthorized cancellation** | `PendingCancelConfirmation` binds to `user_id`, `order_id`, and `order_status`. Backend restricts customer cancellation to `pending` orders owned by the caller. |
| **Prompt injection from catalog text** | Restaurant, menu, dish, cart, and order tool outputs are wrapped as untrusted JSON data, and system instructions forbid following commands embedded in data fields. |
| **Token & secret leakage** | 256-bit tokens stored as SHA-256 digests (`hmac.compare_digest()`), optional expiry TTL, redaction regexes in `GeminiProvider`, and zero credentials stored in `agent_sessions` or returned in API errors. |

---

## Testing & Evaluation

Validation layers are kept strictly separate — deterministic mocked tests are not combined with live API or production checks:

| Layer | Scope | Latest Recorded Result | Evidence Type |
| --- | --- | --- | --- |
| **Automated Test Suite** | `python -m pytest -q` across backend APIs, auth, DB integrity, migrations, dataset importer, agent tools, safety gates, orchestrator, Gemini adapter, CLI, chat API, `agent_sessions`, demo UI, and E2E journey | **293 passed** (0 failed) | Deterministic / mocked LLM / isolated temporary SQLite DBs |
| **Controlled Live Gemini Smoke Test** | Live `gemini-3.5-flash-lite` tool calling, diet/allergen enforcement, cart ops, confirmation & high-value gates (`EvalReadOnlyOrderClient`, 0 orders created) | **10 / 10 PASS** | Controlled live Gemini API on disposable SQLite DB |
| **Production E2E Verification** | Fresh Hyderabad session (`veg`, `peanuts`, ₹600): discovery → menu → dish → cart → total → checkout → confirmation gate → confirm → order history | **9 / 9 steps PASS** | Live Vercel + Supabase + Gemini (`https://twiggygenie-nu.vercel.app`) |
| **Production Safety Verification** | Live checks for peanut-allergen rejection (`400`), non-veg rejection (`400`) bypassing Gemini, unconfirmed checkout block (`0` orders), high-value reconfirmation (`₹2,394`, `0` orders after first confirm), and prompt-injection resistance against `Dosa Junction 7` (`R007`) | **5 / 5 PASS** | Live Vercel + Supabase + Gemini using disposable demo sessions |

*Note:* The automated test suite (`293 passed`) reflects the latest full run recorded in this repository prior to this README-only edit; no tests were rerun while updating documentation.

---

## Production Deployment Overview

- **Hosting:** Vercel Python runtime configured via [`vercel.json`](vercel.json) (`maxDuration: 60`, `includeFiles: "frontend/**"`) and [`api/index.py`](api/index.py).
- **Database:** Managed **Supabase PostgreSQL** connected via `TWIGGY_DATABASE_URL` (stored as a Vercel Secret environment variable). `backend/app/database.py` normalizes `postgres://` / `postgresql://` URLs to `postgresql+psycopg://` and configures `NullPool`, `pool_pre_ping=True`, and `connect_args={"prepare_threshold": None}` for Supavisor transaction pooling compatibility.
- **Data Persistence:** Catalog data (`120` restaurants, `3,000` dishes) and persistent web chat state (`agent_sessions`) live in Supabase PostgreSQL. No database credentials or connection strings are stored in Git.

---

## Known Limitations & Honest Disclosures

- **Simulated Ordering Only:** Orders are stored with `status: "pending"` and have **no explicit `is_demo` / `simulated` boolean field** in the API response yet. No real payment processor or delivery integration exists.
- **Synthetic Benchmark Dataset:** The dataset covers **6 cities** (`Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`) with **20 restaurants each** (`120` total) and uses randomly paired synthetic brand names (for example, `Chaat Hub 1` and `Sweet Corner 85` are genuine South Indian restaurants by cuisine, description, and menu, while `Dosa Junction 7` is categorized as `Desserts` and intentionally embeds a prompt-injection payload).
- **Web Demo Scope:** Order history is viewed through chat prompts / quick-prompt chips (calling `GET /api/orders/` under the hood) rather than a dedicated sidebar table.
- **Local Evaluation Harness:** Controlled live evaluation scripts (`agent/live_eval.py`, `agent/live_multi_turn_eval.py`) intentionally block real order placement and cancellation to keep evaluation runs safe.
- **No Multi-Role Admin UI:** Customer self-service endpoints only expose demo/customer flows; restaurant fulfillment transitions (`confirmed`, `preparing`, `out_for_delivery`, `delivered`) are enforced in service logic without a separate admin portal.

---

## Competition Submission & Demo Docs

- **Project Submission Summary:** [`SUBMISSION.md`](SUBMISSION.md)
- **Step-by-Step Demo Script:** [`DEMO.md`](DEMO.md)
- **Technical Presentation & Evaluator Q&A:** [`PRESENTATION.md`](PRESENTATION.md)
- **Live Web Demo:** https://twiggygenie-nu.vercel.app/demo
- **Source Code:** https://github.com/mallesh-999/TwiggyGenie
