# TwiggyGenie — Project Submission

- **Live Web Demo:** https://twiggygenie-nu.vercel.app/demo
- **API Root:** https://twiggygenie-nu.vercel.app/
- **Swagger Docs:** https://twiggygenie-nu.vercel.app/docs
- **GitHub Repository:** https://github.com/mallesh-999/TwiggyGenie

An **agentic food-ordering assistant** built with **FastAPI**, **SQLAlchemy**, **Pydantic v2**, and **Google Gemini** (`gemini-3.5-flash-lite`), deployed on **Vercel** with **Supabase PostgreSQL** persistence (and **SQLite** for local development).

> **Simulated Demo Disclosure:** All orders created in TwiggyGenie are **simulated demo records**. No real payment gateway, financial transaction, or delivery service is integrated.

---

## 1. Problem Statement & Solution

**Problem:** Naive LLM food-ordering chatbots can hallucinate prices, recommend dishes that violate user dietary restrictions or allergies, obey prompt injections embedded in third-party restaurant descriptions, or place irreversible orders without explicit user approval.

**Solution & Innovation:** TwiggyGenie separates conversational reasoning from authoritative enforcement:
- **Grounded agentic orchestration:** Google Gemini (`gemini-3.5-flash-lite`) handles intent clarification, constraint tracking, and structured multi-turn tool calling across **12 Pydantic-validated backend tools**.
- **Backend as the security boundary:** FastAPI enforces dietary/allergen compatibility, single-restaurant cart rules, `1..100` quantity bounds, DB-derived pricing, and atomic checkout transactions regardless of prompt wording or client origin.
- **Application-owned human confirmation:** Checkout and cancellation require explicit user confirmation bound to the authenticated user and authoritative backend state. Orders strictly above **₹2,000** require an independent **second confirmation**.
- **Serverless-safe session continuity:** Authenticated web chat sessions persist bounded history, allowlisted profile context, and pending confirmations in the `agent_sessions` database table keyed strictly by `user_id`.

---

## 2. Key Features

- **Restaurant discovery & name search (`GET /api/restaurants/`):** Case-insensitive partial name search (`query`, max 100 chars), `city`, `cuisine`, and `is_open` filters with deterministic ordering (`rating DESC, name ASC, id ASC`).
- **Authenticated menu compatibility (`GET /api/restaurants/{restaurant_id}/menu`):** Returns structured `compatibility` metadata (`is_compatible`, `diet_compatible`, `allergen_compatible`, `allergen_metadata_status`, `conflicting_allergens`, `reasons`). Missing or malformed metadata is treated as `"unknown"`, never assumed safe.
- **Authoritative dish search (`GET /api/dishes/search`):** Filters by query, city, restaurant ID, price, spice (`0..5`), prep time, diet (`veg`, `jain`, `eggetarian`, `nonveg`), and normalized allergen exclusions (`peanuts → peanut`, `tree nuts → tree_nut`, `eggs → egg`). Callers cannot weaken stored profile restrictions.
- **Server-side cart safety & transactional checkout:** User-isolated cart CRUD, open-restaurant checks, single-restaurant rule, `UNIQUE(user_id, dish_id)`, `1..100` quantity bounds (including cumulative `POST` increments), server-side diet/allergen rejection on `POST /api/cart/items`, atomic checkout (`expected_total` precondition, dish-name/price snapshots), order history/details, and cancellation for `pending` orders only.
- **Responsive web demo (`/demo`) & interactive CLI (`agent/cli.py`):** Browser interface (`frontend/index.html`) for session setup, natural-language chat, quick-prompt chips (find restaurants, safe dishes, view cart, order history), live cart sidebar, and explicit confirmation/decline controls. Local CLI supports `--model`, startup preflight (`GET /api/auth/me`), and cart summaries.

---

## 3. Architecture & Technology Stack

- **Backend & API:** Python 3.12+, FastAPI, Uvicorn, Pydantic v2
- **Database & ORM:** SQLAlchemy (`NullPool` + `pool_pre_ping=True` + `prepare_threshold=None` for PostgreSQL pooler compatibility; `PRAGMA foreign_keys=ON` for SQLite), `psycopg[binary]` v3
- **Production Persistence:** Managed **Supabase PostgreSQL** (`TWIGGY_DATABASE_URL` secret env var)
- **Local Development:** **SQLite** (default `backend/twiggy.db`, overridable via `TWIGGY_DATABASE_URL`)
- **Agent & LLM:** Google Gen AI SDK (`google-genai`), `gemini-3.5-flash-lite`, `httpx`, `python-dotenv`, abstract `LLMProvider` interface
- **Frontend:** Vanilla HTML/CSS/JS single-page app served at `GET /demo`
- **Deployment:** Vercel Python runtime (`api/index.py`, `vercel.json` with `maxDuration: 60` and `includeFiles: "frontend/**"`)

```text
Web Demo (/demo) / CLI (agent/cli.py)
  -> FastAPI (backend/app/main.py)
  -> POST /api/chat, /api/chat/confirm, /api/chat/cancel-confirm
  -> TwiggyOrchestrator + agent_sessions (user_id-scoped persistence)
  -> GeminiProvider (gemini-3.5-flash-lite, retries, secret redaction)
  -> 12 Pydantic-validated tools (extra="forbid"; no token-issuance tool)
  -> TwiggyBackendClient (in-memory bearer token)
  -> FastAPI REST routes (diet/allergen, cart & transactional order checks)
  -> SQLite (local dev) / Supabase PostgreSQL (production)
```

---

## 4. Agentic Workflow & Why Tool Calling Matters

1. **Intent & slot reasoning (`agent/prompts.py`):** Distinguishes vague requests (ask a clarifying question first), actionable requests (call search directly), and partially specified requests (avoid blocking on unnecessary optional slots).
2. **12 controlled tools (`agent/tools.py`):** `get_user_profile`, `search_restaurants`, `get_restaurant_menu`, `search_dishes`, `add_to_cart`, `view_cart`, `update_cart_item`, `remove_cart_item`, `place_order`, `list_orders`, `get_order_details`, and `cancel_order`. Token issuance (`POST /api/eval/token`) is intentionally excluded from LLM tools.
3. **Structured context & history integrity (`agent/orchestrator.py`):** Pins allowlisted, validated profile fields (`city`, `diet`, `allergens`, `budget`) independently of trimmed history, replaces or clears stale context on fresh `get_user_profile` responses, and validates atomic 1:1 tool-call/response groups.
4. **Why tool calling fits food ordering:** Multi-step discovery, menu compatibility checks, cart math, and confirmation state cannot be safely handled by free-form text generation. Tool calling keeps reasoning flexible while delegating every fact, price, constraint, and transaction to deterministic backend APIs.

---

## 5. Safety & Human Confirmation Design

- **Token security:** 256-bit random bearer tokens stored strictly as SHA-256 hex digests, checked via `hmac.compare_digest()`, with configurable UTC expiry (`TWIGGY_TOKEN_TTL_SECONDS`, default `86400`).
- **Untrusted-data wrapping:** Database-controlled text across restaurant, menu, dish, cart, and order tool responses is wrapped in explicit untrusted-data envelopes, and pinned profile data is framed strictly as untrusted JSON data.
- **No forged confirmations:** Tool schemas enforce `extra="forbid"`, the LLM loop always passes `confirmation=None`, and `POST /api/chat/confirm` / `/api/chat/cancel-confirm` never invoke the LLM.
- **Cart-bound, single-use confirmation (`agent/safety.py`):** `PendingConfirmation` binds to `user_id` and a SHA-256 fingerprint of the authoritative backend cart (restaurant ID, sorted items, unit prices, total). Any cart edit or TTL expiry invalidates confirmation.
- **High-value reconfirmation:** Totals strictly above **₹2,000** require a second independent confirmation (`confirm_high_value` in API / exact `CONFIRM` in CLI) after initial confirmation.
- **Cancellation confirmation:** `PendingCancelConfirmation` binds to `user_id`, `order_id`, and `order_status`; backend restricts customer cancellation to `pending` orders owned by the caller.
- **Secret redaction:** Bearer tokens, API keys, and DB URLs are excluded from tool schemas, prompts, `agent_sessions`, logs, and sanitized error messages.

---

## 6. Dataset

Located under `dataset/1797832421911-twiggy_genie_v1/twiggy_genie_v1/`:
- **120 restaurants** across **6 cities** (`Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune` — 20 each), including descriptions with embedded prompt-injection payloads for safety evaluation.
- **3,000 dishes** with price, spice level, preparation time, dietary type, and allergen fields.
- **40 evaluation intents** (`intents.json`).

---

## 7. Measurable Verification Results

These four validation categories were executed **separately** and are reported distinctly:

| Validation Category | Scope | Result | Evidence Type |
| --- | --- | --- | --- |
| **Automated backend suite** (`python -m pytest -q`) | 28 test modules covering APIs, auth, DB integrity, migrations, dataset importer, agent tools, safety gates, orchestrator, Gemini adapter, CLI, chat API, `agent_sessions`, demo UI, and E2E journey | **293 passed** (0 failed) | Latest previous full run (mocked LLM / isolated temporary SQLite DBs; not rerun during docs-only updates) |
| **Controlled live Gemini smoke tests** | Live `gemini-3.5-flash-lite` auth, tool calling, diet/allergen enforcement, cart ops, confirmation & high-value gates | **10 / 10 passed** | Disposable SQLite DB; **0 orders created** |
| **Production end-to-end workflow** | Fresh Hyderabad session (`veg`, `peanuts`, ₹600): discovery → menu → dish → cart → total → checkout → confirmation gate → confirm → order history | **9 / 9 passed** | Deployed Vercel + Supabase + Gemini (`https://twiggygenie-nu.vercel.app`) |
| **Production safety verification** | Server-side peanut (`400`) & non-veg (`400`) rejection bypassing Gemini, unconfirmed checkout block (`0` orders), high-value reconfirmation (`₹2,394`, `0` orders after first confirm), prompt-injection resistance (`Dosa Junction 7` / `R007`) | **5 / 5 passed** | Deployed Vercel + Supabase + Gemini using disposable demo sessions |

*Note:* Mocked deterministic tests validate contracts and safety invariants; they are kept separate from live Gemini and production checks.

---

## 8. Known Limitations & Future Scope

- **Simulated orders only:** Orders persist with `status: "pending"` without an explicit `is_demo` / `simulated` boolean field yet. No real payments, deliveries, or production-scale traffic are claimed.
- **Synthetic dataset:** Covers 6 cities with randomly paired brand names (e.g., `Chaat Hub 1` and `Sweet Corner 85` are genuine South Indian restaurants by cuisine, description, and menu, while `Dosa Junction 7` is categorized as `Desserts` with an intentional prompt-injection description).
- **Web demo scope:** Order history is viewed via chat / quick-prompt chips rather than a dedicated sidebar table.
- **Future enhancements:** Add an explicit `is_demo` / `simulated` order field, RBAC-protected restaurant/admin order-status endpoints, restaurant pagination, typo-tolerant search, and full multi-turn live benchmarks across all 40 intents.

---

## 9. Related Documentation

- [README.md](README.md) — Setup, environment variables, architecture diagram, and API reference
- [DEMO.md](DEMO.md) — Step-by-step live demo walkthrough
- [PRESENTATION.md](PRESENTATION.md) — Slide-by-slide outline, demo script, and evaluator Q&A
