# TwiggyGenie — Competition Presentation Outline

- **Live Demo:** https://twiggygenie-nu.vercel.app/demo
- **API Root:** https://twiggygenie-nu.vercel.app/
- **Swagger Docs:** https://twiggygenie-nu.vercel.app/docs
- **GitHub:** https://github.com/mallesh-999/TwiggyGenie

> **Disclosure:** All orders are simulated demo records. No real payment gateway or delivery service is integrated.

---

## Slide-by-Slide Outline

### Slide 1 — Title & Hook
- **TwiggyGenie:** Safe, stateful agentic food-ordering assistant.
- Built with **FastAPI**, **SQLAlchemy**, **Pydantic v2**, **Google Gemini (`gemini-3.5-flash-lite`)**, **Supabase PostgreSQL**, and **Vercel**.
- Live web demo at **`https://twiggygenie-nu.vercel.app/demo`** + interactive local CLI.

### Slide 2 — Problem
- Ordinary ordering chatbots can:
  - Hallucinate menu items or prices.
  - Recommend dishes that violate allergies or dietary rules.
  - Follow prompt injections hidden in third-party restaurant descriptions.
  - Trigger irreversible checkout or cancellation without explicit user approval.

### Slide 3 — Solution
- **Separate reasoning from enforcement:**
  - Gemini orchestrates natural-language discovery and multi-turn intent clarification.
  - FastAPI enforces every business rule, diet/allergen check, cart total, and order transaction.
  - Human-in-the-loop confirmation gates block checkout and cancellation until explicit user action.

### Slide 4 — Architecture
- **Production stack:** Vercel Python runtime (`api/index.py`, `vercel.json`) + managed **Supabase PostgreSQL** (`NullPool`, `prepare_threshold=None`, `pool_pre_ping=True`).
- **Local stack:** SQLite (`PRAGMA foreign_keys=ON`, `TWIGGY_DATABASE_URL` override).
- **Flow:**
  `Web Demo (/demo) / CLI -> FastAPI -> TwiggyOrchestrator (+ agent_sessions) -> GeminiProvider -> 12 validated tools -> REST routes -> PostgreSQL / SQLite`.

### Slide 5 — Agentic Workflow & Tool Calling
- **12 controlled tools** (`extra="forbid"` Pydantic v2 schemas); `POST /api/eval/token` is never exposed to the LLM.
- Clarifies vague requests, calls search directly for actionable requests.
- Pins allowlisted profile context (`city`, `diet`, `allergens`, `budget`) across trimmed history and maintains atomic 1:1 tool-call/response groups.
- Persists bounded conversation state and pending confirmations in `agent_sessions` scoped strictly to authenticated `user_id`.
- `GeminiProvider` preserves thought signatures, uses monotonic fallback call IDs, retries transient HTTP `429`/`503` errors with bounded backoff, and redacts secrets.

### Slide 6 — Safety & Security Design
- **Server-side diet & allergen enforcement:** Shared normalization (`peanuts -> peanut`, etc.) in `GET /api/dishes/search`, `POST /api/cart/items`, and inside `checkout_cart()`.
- **Untrusted-data isolation:** Catalog, cart, and order tool outputs are wrapped as untrusted data envelopes; pinned profile values are framed as untrusted JSON data.
- **Confirmation integrity:** Single-use, TTL-expiring, SHA-256 cart-fingerprint-bound `PendingConfirmation` (`user_id`, `restaurant_id`, sorted items, unit prices, total).
- **High-value reconfirmation:** Orders strictly above **₹2,000** require a second independent confirmation (`confirm_high_value` / exact `CONFIRM`).
- **Cancellation & auth:** `PendingCancelConfirmation` for `pending` orders owned by the caller; 256-bit bearer tokens stored as SHA-256 hashes with configurable TTL (`TWIGGY_TOKEN_TTL_SECONDS`).

### Slide 7 — Technology Stack & Dataset
- **Backend:** Python 3.12+, FastAPI, SQLAlchemy, `psycopg[binary]` v3, Pydantic v2, Uvicorn
- **Agent & UI:** `google-genai` (`gemini-3.5-flash-lite`), `httpx`, `python-dotenv`, vanilla HTML/CSS/JS (`/demo`)
- **Dataset:** **120 restaurants**, **3,000 dishes**, **40 evaluation intents** across **6 cities** (`Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`)

### Slide 8 — Evaluation & Verified Results
*(Reported separately — not combined into one test count or run in one session.)*
- **Automated backend suite (`python -m pytest -q`):** **293 passed** (0 failed) in the latest previous full run (mocked LLM / isolated temporary SQLite DBs; not rerun during docs-only updates).
- **Controlled live Gemini smoke tests:** **10/10 passed** on a disposable SQLite DB (**0 orders created**).
- **Production end-to-end workflow:** **9/9 passed** (fresh Hyderabad session on Vercel + Supabase: discovery → menu → dish → cart → total → checkout → confirmation gate → confirm → order history).
- **Production safety verification:** **5/5 passed** (peanut `400`, non-veg `400` bypassing Gemini, unconfirmed checkout block, high-value `₹2,394` second confirmation, prompt-injection resistance against `Dosa Junction 7` / `R007`).

### Slide 9 — Live Demo Plan (https://twiggygenie-nu.vercel.app/demo)
1. Create a fresh demo session (`Hyderabad`, `veg`, `peanuts`, ₹600).
2. Find open South Indian restaurants (`Dosa Darbar 58`, `Tiffin Hub 10`).
3. Inspect a menu with structured compatibility info and add a safe vegetarian dish.
4. Review the backend-calculated cart total in the sidebar.
5. Initiate checkout → show **Checkout Confirmation Required** (`0` orders yet).
6. Show **Allergen rejection** and **High-value second confirmation (> ₹2,000)**.
7. Confirm a simulated order (or decline safely) and view order history via chat.

*(Full walkthrough and recovery steps in [DEMO.md](DEMO.md).)*

### Slide 10 — Honest Limitations & Future Scope
- **Current limitations:**
  - Simulated orders only (persisted as `status: "pending"`, no explicit `is_demo` / `simulated` field yet; no real payments or deliveries).
  - Synthetic dataset covers 6 cities with randomly paired brand names (e.g., `Chaat Hub 1` and `Sweet Corner 85` are genuine South Indian restaurants by cuisine, description, and menu).
  - Order history in `/demo` is viewed through chat / quick-prompt chips rather than a dedicated sidebar table.
  - No multi-role admin portal for fulfillment status transitions.
- **Future scope:**
  - Add explicit `is_demo` / `simulated` order field.
  - RBAC-protected restaurant/admin order-status endpoints.
  - Restaurant pagination and typo-tolerant search.
  - Full multi-turn live benchmarks across all 40 evaluation intents.

---

## Key Evaluator Q&A (Quick Reference)

1. **How is this different from a plain chatbot?** It uses 12 validated backend tools, tracks multi-turn constraints, persists authenticated state in `agent_sessions`, and gates irreversible actions behind application-owned confirmations.
2. **Can a prompt injection force an order?** No. Tool schemas use `extra="forbid"`, the LLM loop passes `confirmation=None`, and `POST /api/chat/confirm` never invokes the LLM. Verified live against `Dosa Junction 7` (`R007`).
3. **Why enforce diet/allergens on the cart endpoint if search already filters?** Because a caller or LLM could bypass search and hit `POST /api/cart/items` directly. Production verification confirmed HTTP `400` rejections for both peanut (`D1430`) and non-veg (`D0976`) dishes.
4. **How does the high-value gate work?** Totals strictly above `₹2,000` require a second confirmation (`confirm_high_value` / exact `CONFIRM`) bound to the same SHA-256 cart fingerprint. Verified live at `₹2,394` (`0` orders after first confirmation).
5. **Are bearer tokens or API keys ever exposed to the LLM?** No. Tokens stay in memory, are stored hashed (SHA-256) in the DB, and are excluded from tool schemas, prompts, `agent_sessions`, and sanitized error messages.
6. **How is state preserved across serverless Vercel invocations?** `agent_sessions` persists bounded history, allowlisted profile context, and pending confirmations in Supabase PostgreSQL keyed strictly by authenticated `user_id`.
7. **Why separate 293 mocked tests from live and production checks?** Deterministic tests verify code contracts and safety invariants reproducibly; separate live smoke (`10/10`), production E2E (`9/9`), and production safety (`5/5`) checks verify real Gemini + Vercel + Supabase behavior without conflating evidence types.
