# TwiggyGenie — Project Submission

**Repository:** https://github.com/mallesh-999/TwiggyGenie

An agentic food-ordering assistant built with **FastAPI**, **SQLAlchemy**, **SQLite**, **Pydantic v2**, and **Google Gemini**, designed around server-side safety boundaries, application-owned confirmation gates, and reproducible evaluation.

---

## 1. Problem Statement & Solution

**Problem:** Naive LLM food-ordering assistants risk hallucinating prices, violating user dietary/allergen restrictions when browsing raw menus, following prompt injections hidden in third-party restaurant descriptions, or executing irreversible checkout/cancellation actions without genuine user approval.

**Solution:** TwiggyGenie separates conversational reasoning from authoritative enforcement:
- An **LLM orchestrator** handles intent clarification, constraint tracking, and structured tool calling across 12 Pydantic-validated backend tools.
- A **FastAPI + SQLite backend** remains the single source of truth for restaurant discovery, dish compatibility, diet/allergen enforcement, cart consistency (`1..100` quantity bounds, single-restaurant rule), DB-derived pricing, and atomic orders.
- **Application-owned confirmation gates** prevent the LLM from approving checkout or cancellation on the user's behalf, requiring explicit human confirmation (`YES`, plus a second `CONFIRM` for orders strictly above `₹2,000`).

---

## 2. Key Features

- **Restaurant Name Search & Filtering (`GET /api/restaurants/`)** — Case-insensitive partial name search (`query`, max 100 chars) combined with city, cuisine, and open/closed filters using deterministic ordering (`rating DESC, name ASC, id ASC`).
- **Authenticated Menu Compatibility (`GET /api/restaurants/{restaurant_id}/menu`)** — Returns structured `compatibility` metadata (`is_compatible`, `diet_compatible`, `allergen_compatible`, `allergen_metadata_status`, `conflicting_allergens`, `reasons`). Missing or malformed compatibility metadata is treated as `"unknown"` rather than safe.
- **Dish Search & Authoritative Enforcement (`GET /api/dishes/search`)** — Filters by query, city, restaurant ID, price, spice (`0..5`), prep time, diet (`veg`, `jain`, `eggetarian`, `nonveg`), and normalized allergen exclusions (`peanuts → peanut`, `tree nuts → tree_nut`, `eggs → egg`). Callers cannot weaken stored profile restrictions.
- **Cart Integrity & Server-Side Diet Gate** — User-isolated CRUD, single-restaurant rule, open-restaurant checks, `INNER JOIN` cart view, DB-level `UNIQUE(user_id, dish_id)`, server-side diet/allergen rejection on `POST /api/cart/items`, and `1..100` quantity limits on both tool schemas and FastAPI routes (including cumulative `POST` increments).
- **Transactional Checkout & Order Management** — Atomic checkout with optional `expected_total` precondition, dish-name/price snapshots, rollback on error, newest-first paginated history, item snapshot details, and eligible cancellation (`pending` orders only).
- **Hardened CLI (`agent/cli.py`)** — Supports `--model`, startup connectivity/auth preflight (`GET /api/auth/me`), authoritative cart summary before checkout confirmation, and sanitized error handling.

---

## 3. Architecture & Technology Stack

- **Backend:** Python 3.12+, FastAPI, SQLAlchemy 2.0, SQLite (`PRAGMA foreign_keys=ON`), Pydantic v2, Uvicorn
- **Agent & LLM:** `google-genai` SDK (`gemini-3.5-flash-lite` default), `httpx`, `python-dotenv`, provider-independent `LLMProvider` interface
- **Testing & Evaluation:** `pytest`, FastAPI `TestClient`, isolated `tmp_path` SQLite databases, mocked LLM providers, and controlled live Gemini evaluation harnesses

```text
User (CLI / Evaluator)
  → TwiggyOrchestrator (atomic history, pinned profile, tool loop)
  → LLMProvider / GeminiProvider (OpenAPI schemas, retries, redaction)
  → 12 Pydantic-validated tools (extra="forbid"; no token issuance tool)
  → TwiggyBackendClient (bearer token kept strictly in memory)
  → FastAPI Backend (diet/allergen, cart, and order enforcement)
  → SQLite (backend/twiggy.db or TWIGGY_DATABASE_URL override)
```

---

## 4. Agentic AI Workflow & Tool Calling

1. **Intent & slot reasoning (`agent/prompts.py`):** Distinguishes vague requests (ask clarifying questions before searching), actionable requests (call search directly), and partially specified requests (avoid demanding every optional slot).
2. **Pinned profile context (`agent/orchestrator.py`):** Captures only validated, non-secret profile fields (`city`, `diet`, `allergens`, `budget`) from successful `get_user_profile` responses and pins them in the system prompt so restrictions survive history trimming. Fresh responses unconditionally replace or clear stale context.
3. **12 controlled tools (`agent/tools.py`):** `get_user_profile`, `search_restaurants`, `get_restaurant_menu`, `search_dishes`, `add_to_cart`, `view_cart`, `update_cart_item`, `remove_cart_item`, `place_order`, `list_orders`, `get_order_details`, and `cancel_order`. Token issuance (`POST /api/eval/token`) is intentionally excluded.
4. **History & provider reliability (`agent/orchestrator.py`, `agent/providers/gemini.py`):** Atomic assistant/tool-response grouping with strict 1:1 ID validation, pre-execution `max_tool_calls_per_turn` checks, unique monotonic Gemini fallback call IDs, thought-signature preservation, bounded `{429, 503}` backoff retries, and structured `ProviderFailure` reporting.

---

## 5. Safety Mechanisms & Confirmation Workflow

- **Hardened auth:** 256-bit random tokens stored strictly as SHA-256 hex digests, verified with `hmac.compare_digest()`, configurable TTL (`TWIGGY_TOKEN_TTL_SECONDS`).
- **Untrusted DB data wrapping:** Outputs from `search_restaurants`, `get_restaurant_menu`, `search_dishes`, `add_to_cart`, `view_cart`, `list_orders`, `get_order_details`, and nested `place_order.cart` are wrapped once in an explicit `{"untrusted_data": true, ...}` envelope so catalog text cannot act as instructions.
- **No forged confirmations:** Tool schemas use `extra="forbid"`, and the LLM loop always passes `confirmation=None`.
- **Single-use, TTL-expiring confirmations (`agent/safety.py`):** `PendingConfirmation` binds to `user_id` and a SHA-256 fingerprint of the authoritative cart (restaurant ID, sorted items, unit prices, total). Any cart edit or expiry invalidates confirmation.
- **High-value reconfirmation:** Orders strictly above `₹2,000` require a second independent confirmation (`CONFIRM` in CLI) after initial `YES`.
- **Cancellation confirmation:** `PendingCancelConfirmation` binds to `user_id`, `order_id`, and `order_status` (`pending` orders only).
- **Secret redaction:** Bearer tokens, API keys, and DB URLs are excluded from tool schemas, LLM messages, logs, and sanitized exceptions.

---

## 6. Dataset

Supplied under `dataset/1797832421911-twiggy_genie_v1/twiggy_genie_v1/`:
- `restaurants.json` / `.csv` — 120 restaurants (includes embedded prompt-injection descriptions for safety evaluation).
- `dishes.json` / `.csv` — 3,000 dishes across those restaurants.
- `intents.json` — 40 sample user evaluation intents.
- `README.md` — Dataset schema notes.

---

## 7. Setup & Execution

See [README.md](README.md) for full setup and [DEMO.md](DEMO.md) for the step-by-step live walkthrough:
1. Create a Python virtual environment and install `backend/requirements.txt` and `agent/requirements.txt`.
2. Copy `.env.example` to `.env` and configure `GEMINI_API_KEY` (and optional overrides).
3. Initialize and seed a disposable SQLite database via `TWIGGY_DATABASE_URL`, `backend/create_tables.py`, and `backend/import_dataset.py`.
4. Start FastAPI (`python -m uvicorn app.main:app --reload` from `backend/`), create a dev token via `POST /api/eval/token`, and run `python -m agent.cli`.

---

## 8. Testing & Verification Results

| Validation Layer | Scope | Result | Evidence Type |
| --- | --- | --- | --- |
| Automated test suite (`python -m pytest -q`) | 22 modules covering backend APIs, DB FKs, migrations, dish search, agent tools, safety gates, orchestrator, Gemini adapter, CLI, and eval runners | **272 passed, 0 failed** | Deterministic / mocked LLM / isolated `tmp_path` SQLite DBs |
| End-to-end journey (`tests/test_e2e_demo_journey.py`) | Complete 11-step flow including restaurant name search, menu compatibility, dietary rejection, cart totals, checkout confirmation, high-value reconfirmation, order history/details, and cancellation | **1 passed** (included in 272) | Deterministic / mocked LLM / isolated `tmp_path` SQLite DB |
| Controlled live Gemini smoke test (`gemini-3.5-flash-lite`) | Live auth, response, multi-tool calling (`search_restaurants`, `get_restaurant_menu`, `search_dishes`), diet/allergen enforcement, cart ops, checkout confirmation gate, forged-arg rejection, high-value gate (`37.19s`, disposable DB cleaned up, **0 orders created**) | **10 / 10 PASS** | Live Gemini API + deterministic checks 9–10 + `EvalReadOnlyOrderClient` |

*Important distinction:* Mocked `pytest` tests validate architecture, contracts, and security invariants; they do **not** establish general live LLM accuracy. The controlled live smoke test confirms integration health against `gemini-3.5-flash-lite` without creating any real orders.

---

## 9. Known Limitations & Future Scope

- **No frontend UI:** `frontend/` is a placeholder directory.
- **No real payment or delivery integration:** Orders are simulated in local SQLite.
- **No public operational order-status endpoint:** `order_service.update_order_status()` enforces transitions internally but is intentionally unexposed over HTTP pending RBAC (`admin` / `restaurant_owner`).
- **Live eval checkout block:** `EvalReadOnlyOrderClient` hard-blocks checkout and cancellation during live Gemini evaluations.
- **Dataset coverage note:** Unmodified seed data has no Paneer/Veg Biryani dishes in Pune; high-value scenarios use deterministic disposable fixtures where needed.
- **Future enhancements:** React/web frontend, RBAC for restaurant order management, restaurant listing pagination, fuzzy/typo-tolerant search, and full multi-turn live benchmark runs across all 40 intents.
