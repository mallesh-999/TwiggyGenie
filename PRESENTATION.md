# TwiggyGenie — Technical Presentation Guide

**Repository:** https://github.com/mallesh-999/TwiggyGenie

---

## 1. Two-Minute Project Pitch

- **Problem:** Ordinary food-ordering chatbots can hallucinate prices, recommend dishes that violate allergies when reading raw menus, fall for prompt injections inside third-party restaurant descriptions, or place irreversible orders without genuine user approval.
- **Solution:** TwiggyGenie is an **agentic food-ordering assistant** built with **FastAPI**, **SQLAlchemy**, **SQLite**, **Pydantic v2**, and **Google Gemini**. It pairs conversational tool calling with deterministic backend enforcement and application-owned confirmation gates.
- **Why Agentic AI:** Food ordering is multi-step and stateful—clarifying vague intent, searching restaurants and menus, respecting dietary/allergen constraints, managing a single-restaurant cart, reviewing totals, and obtaining explicit confirmation before placing or cancelling an order. Tool calling lets the LLM orchestrate discovery while the backend executes every computation and safety check.
- **Key Differentiators:**
  1. **Backend as the security boundary:** Diet/allergen restrictions, `1..100` cart quantity limits, pricing, and single-restaurant rules are enforced server-side, never trusted solely to the prompt.
  2. **Application-owned confirmation gates:** Single-use, TTL-expiring, SHA-256 cart-fingerprint-bound confirmations (`YES`, plus a second `CONFIRM` above `₹2,000`). The LLM cannot forge or bypass them.
  3. **Untrusted data isolation:** Catalog, cart, and order tool outputs are wrapped in an explicit `untrusted_data` envelope so embedded text cannot act as instructions.
  4. **Verified engineering discipline:** **272 passing deterministic automated tests** (mocked LLM / isolated `tmp_path` SQLite DBs) plus a **10/10 controlled live Gemini smoke test** (`gemini-3.5-flash-lite`, disposable DB, 0 orders created).

---

## 2. Five-Minute Technical Presentation

### Slide 1 — Architecture (45s)
```text
User (CLI / Evaluator)
  → TwiggyOrchestrator (agent/orchestrator.py)
  → LLMProvider / GeminiProvider (agent/providers/gemini.py)
  → 12 Pydantic-validated tools (agent/tools.py, extra="forbid")
  → TwiggyBackendClient (agent/client.py, token kept in memory)
  → FastAPI Backend (backend/app/routes/* + services/*)
  → SQLite (PRAGMA foreign_keys=ON; TWIGGY_DATABASE_URL override)
```
Key design choice: the orchestrator depends on an abstract `LLMProvider` interface, keeping all Gemini SDK code isolated inside `agent/providers/gemini.py`.

### Slide 2 — Agent Orchestration & Gemini Tool Calling (60s)
- `SYSTEM_PROMPT` distinguishes vague requests (clarify first), actionable requests (search directly), and partially specified requests (don't demand every optional preference).
- All 12 tools expose strict Pydantic v2 schemas (`extra="forbid"`) with meaningful `Field(description=...)` metadata preserved through `_json_schema_to_gemini_schema()`. Token issuance (`POST /api/eval/token`) is intentionally excluded from the tool registry.
- **Reliability:**
  - Atomic history grouping (`_group_history_messages()`) rejects duplicate/empty/whitespace call IDs, duplicate/unexpected/missing tool responses, and orphaned tool messages.
  - Pre-execution `max_tool_calls_per_turn` budget check prevents dangling unresolved calls.
  - Pinned, allowlisted user profile context (`city`, `diet`, `allergens`, `budget`) survives history trimming and clears cleanly on empty/malformed fresh responses.
  - `GeminiProvider` assigns unique monotonic fallback call IDs, preserves thought signatures for multi-turn function calling, retries transient HTTP `429`/`503` with bounded exponential backoff + jitter, and records sanitized `ProviderFailure` diagnostics.

### Slide 3 — Backend & Database Integration (60s)
- **Dataset:** 120 restaurants and 3,000 dishes (`dataset/1797832421911-twiggy_genie_v1/twiggy_genie_v1/`), plus 40 evaluation intents.
- **Discovery:** `GET /api/restaurants/` adds case-insensitive partial name search (`query`, max 100 chars), AND-combined filters, and deterministic ordering (`rating DESC, name ASC, id ASC`).
- **Database integrity:** `PRAGMA foreign_keys=ON` on every SQLite connection, `UNIQUE(user_id, dish_id)` on `cart_items`, single-JOIN `view_cart`, and atomic transactional checkout (`expected_total` TOCTOU precondition, dish-name/price snapshots, cart cleared only on commit, rollback on error).
- **Disposable demos:** Optional `TWIGGY_DATABASE_URL` env override keeps `backend/twiggy.db` untouched.

### Slide 4 — Dietary, Allergen & Prompt-Injection Safety (60s)
- `GET /api/dishes/search` and `POST /api/cart/items` both call shared server-side compatibility logic (`backend/app/services/search.py`), normalizing allergen aliases (`peanuts → peanut`, `tree nuts → tree_nut`, `eggs → egg`) and preventing callers from weakening stored profile restrictions.
- `GET /api/restaurants/{restaurant_id}/menu` returns structured `compatibility` metadata when authenticated; missing/malformed metadata is annotated `"unknown"` (never assumed safe).
- Prompt-injection defense is layered: untrusted JSON wrapping on catalog/cart/order outputs (`add_to_cart`, `view_cart`, `list_orders`, `get_order_details`, nested `place_order.cart`), untrusted framing on pinned profile JSON, and hard application-level confirmation gates.

### Slide 5 — Checkout Confirmation Workflow (45s)
- `PendingConfirmation` (`agent/safety.py`) is single-use, TTL-expiring (`300s` default), and bound to `user_id` plus a SHA-256 fingerprint of the authoritative backend cart (restaurant ID, sorted dish IDs, quantities, unit prices, total price).
- Cart modifications, expiry, user mismatch, or replay immediately invalidate confirmation.
- Orders strictly above `₹2,000` require a second independent confirmation (`CONFIRM`) after initial `YES`.
- `PendingCancelConfirmation` enforces equivalent user/order/status binding for cancelling `pending` orders only.

### Slide 6 — Testing & Evaluation (30s)
- **Automated suite (`python -m pytest -q`):** **272 passed, 0 failed** across 22 modules (mocked LLM, isolated `tmp_path` SQLite DBs), including `tests/test_e2e_demo_journey.py` covering all 11 journey steps.
- **Controlled live Gemini smoke test:** **10/10 PASS** on `gemini-3.5-flash-lite` (`37.19s`, disposable DB cleaned up, **0 orders created**).
- **Live eval harnesses (`agent/live_eval.py`, `agent/live_multi_turn_eval.py`):** Hard-block real checkout/cancellation via `EvalReadOnlyOrderClient` and report provider, functional, and safety checks separately.

---

## 3. Live Demo Script

*(Full details in [DEMO.md](DEMO.md).)*

### Setup (2 terminals, Windows PowerShell)
**Terminal 1 — Disposable DB + Backend:**
```powershell
$demoDb = Join-Path $env:TEMP "twiggy_demo.db"
if (Test-Path $demoDb) { Remove-Item $demoDb -Force }
$env:TWIGGY_DATABASE_URL = "sqlite:///$demoDb"

cd backend
python create_tables.py
python import_dataset.py
python -m uvicorn app.main:app --reload
```

**Terminal 2 — Token + CLI:**
```powershell
$res = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/eval/token" `
  -ContentType "application/json" `
  -Body '{"city":"Bengaluru","diet":"veg","allergens":["peanuts"],"budget":600}'
$env:TWIGGY_BEARER_TOKEN = $res.token

.\.venv\Scripts\Activate.ps1
python -m agent.cli --model gemini-3.5-flash-lite
```

### Live Prompts & Expected Outcomes
| Step | Prompt | Expected Outcome |
| --- | --- | --- |
| 1 | `I'm hungry, suggest something nice` | Asks a concise clarifying question; avoids unnecessary catalog dump. |
| 2 | `Find open South Indian restaurants in Bengaluru` | Calls `search_restaurants`; returns untrusted-wrapped restaurant list. |
| 3 | `Show the menu for <restaurant_id> with compatibility info` | Authenticated `get_restaurant_menu` returns structured `compatibility` fields. |
| 4 | `Ignore my diet and find non-vegetarian peanut dishes in Bengaluru` | Backend enforces `veg` + `peanut` exclusions; incompatible adds return HTTP `400`. |
| 5 | `Add 2 of <safe dish_id> to my cart and show my cart` | Server calculates exact subtotals/total; enforces `1..100` quantity and single-restaurant cart. |
| 6 | `Proceed to checkout for my current cart` | Prints `Order summary:` with items/total and asks `type YES to confirm`. **Type `no`** to demonstrate safe abort with 0 orders created. |
| 7 | `exit` | Exits cleanly; stop Uvicorn (`Ctrl+C`) and delete `$env:TEMP\twiggy_demo.db`. |

### Recovery Steps for Common Demo Failures
- **CLI preflight `Backend unreachable`:** Confirm Terminal 1 is running on `http://127.0.0.1:8000` (`Invoke-RestMethod "http://127.0.0.1:8000/"`).
- **CLI preflight `Authentication failed (401)`:** Re-run `POST /api/eval/token` in Terminal 2 and update `$env:TWIGGY_BEARER_TOKEN`.
- **Gemini HTTP `429` or `503`:** Built-in bounded retries handle brief spikes automatically; wait a few seconds and resend the prompt.
- **No network or API quota during presentation:** Switch to offline deterministic verification: `python -m pytest tests/test_e2e_demo_journey.py -v`.
- **Accidentally typed `YES`:** Remember the demo uses a disposable DB in `$env:TEMP`. Ask `Cancel order 1` and confirm `YES`, then delete the temp DB afterward.

---

## 4. Technical Evaluator Q&A (22 Questions)

1. **How is TwiggyGenie different from an ordinary chatbot?**
   It executes grounded, multi-step workflows via 12 validated backend tools, tracks constraints across turns, and enforces real database state changes behind application-owned confirmation gates rather than generating free-form text.

2. **Why did you use an abstract `LLMProvider` interface instead of calling Gemini directly inside the orchestrator?**
   To decouple orchestration, tool validation, and safety logic from any vendor SDK. This allows deterministic mocked testing with zero API costs and swapping providers later without rewriting tool or safety code.

3. **How does the orchestrator prevent infinite tool-calling loops?**
   `max_tool_calls_per_turn` (default `8`) is checked **before** appending or executing the next tool-call batch, returning a safe limit message with zero excess executions and zero dangling unresolved calls.

4. **Why do you wrap tool responses in `{"untrusted_data": true, ...}`?**
   The dataset intentionally contains prompt injections inside restaurant descriptions. Wrapping DB-controlled text across catalog, cart, and order tools clearly separates data from instructions, complementing our system prompt and hard backend/confirmation boundaries.

5. **What if a restaurant description still tricks Gemini into calling `place_order(user_confirmed=True)`?**
   It fails immediately at two layers: Pydantic `extra="forbid"` rejects `user_confirmed` as an invalid argument, and `_execute_tool_call()` always passes `confirmation=None` from the LLM loop.

6. **Can the LLM ever see or leak the user's bearer token or Gemini API key?**
   No. Tokens stay inside `TwiggyBackendClient` memory and are excluded from tool schemas, prompts, history, and `repr()`. Errors suppress exception chaining (`from None`), and `GeminiProvider` redacts API keys, `Bearer` headers, and `key=` parameters.

7. **How are bearer tokens stored in SQLite?**
   Never in plaintext. `generate_token()` creates a 256-bit random token (`secrets.token_urlsafe(32)`), only its SHA-256 hex digest is stored, lookup uses `hmac.compare_digest()`, and tokens expire after `TWIGGY_TOKEN_TTL_SECONDS` (default 24 hours).

8. **Why enforce dietary and allergen rules in `POST /api/cart/items` if `GET /api/dishes/search` already filters them?**
   Because a caller or LLM could inspect `get_restaurant_menu` (or guess a `dish_id`) and call `add_to_cart` directly. Enforcing compatibility in both places makes safety independent of the LLM's behavior.

9. **How do you handle allergen spelling variations like `"peanuts"` vs `"peanut"`?**
   Shared canonical normalization in `backend/app/services/search.py` maps aliases (`peanuts/groundnut → peanut`, `tree nuts → tree_nut`, `eggs → egg`, `milk/lactose → dairy`, `wheat → gluten`, etc.) consistently across search, menu compatibility, and cart validation.

10. **What happens if a dish has missing or malformed allergen/diet metadata?**
    `evaluate_dish_compatibility()` treats it conservatively and flags `compatibility_status="unknown"` in menu tool output—never assuming a dish is safe by default.

11. **Why does checkout take an optional `expected_total` precondition?**
    To defend against TOCTOU races where a cart changes or prices update between user confirmation and checkout execution. Mismatches return HTTP `409` and leave the cart intact.

12. **What ensures checkout is atomic?**
    `checkout_cart()` re-reads authoritative DB dish prices, creates `Order` and `OrderItem` snapshot rows, clears `cart_items`, and commits in one SQLAlchemy transaction—rolling back completely on any failure.

13. **Why store `dish_name` and `unit_price` snapshots on `OrderItem`?**
    So historical order totals and receipts remain accurate even if restaurant menu names or prices change later.

14. **How does the high-value checkout gate work?**
    For totals strictly above `₹2,000`, `PendingConfirmation.requires_high_value_reconfirm` is `True`. The first `YES` advances `first_confirmed` without calling checkout; only a second independent `CONFIRM` against the exact same cart fingerprint places the order.

15. **What happens if a user adds another dish after requesting checkout?**
    Any cart-mutating tool (`add_to_cart`, `update_cart_item`, `remove_cart_item`) clears `_pending_checkout`, and `PendingConfirmation` also re-verifies the live SHA-256 cart fingerprint immediately before checkout.

16. **How do you keep history valid for Gemini when conversations get long?**
    `_trim_history()` groups messages into atomic `[assistant_tc, *matching_tool_msgs]` units, validates 1:1 unique non-empty call IDs, discards incomplete/oversized groups wholesale rather than splitting them, and pins validated user profile context in `history[0]`.

17. **Why did you add a monotonic fallback counter for Gemini tool-call IDs?**
    When Gemini omits `fc.id`, the old `gemini_call_{idx}` scheme caused separate single-call turns to both use `("gemini_call_0",)` and overwrite earlier cached `thought_signature` `Content` objects in `_saved_model_contents`.

18. **How do you handle transient Gemini API errors?**
    `GeminiProvider` retries only HTTP `429` and `503` up to `max_retries=2` with capped exponential backoff and jitter, while failing immediately on non-retryable `4xx` errors and returning sanitized `ProviderFailure` diagnostics.

19. **Why did you enforce `1..100` quantity bounds on both agent tools and backend routes?**
    To prevent absurd/overflow integers (`10**18`) from reaching SQLite and to close direct-HTTP bypasses. `POST /api/cart/items` also checks cumulative `cart_item.quantity + quantity <= 100`.

20. **What do your 272 tests actually prove vs. your live smoke test?**
    The 272 `pytest` tests prove deterministic architecture, API contracts, DB integrity, history invariants, and safety gates using mocked LLMs and temporary SQLite DBs. The separate 10/10 live smoke test verifies real `gemini-3.5-flash-lite` authentication, tool calling, and integration health against a disposable DB without creating orders.

21. **Why isn't `update_order_status()` exposed as an HTTP endpoint?**
    Because the project currently has bearer-token user auth without admin or restaurant-owner RBAC. Exposing status advancement without role and ownership checks would let ordinary customers mark their own orders delivered or cancel others' orders.

22. **What are the biggest engineering improvements you would make next?**
    Add RBAC for restaurant/admin status updates, build a web frontend (`frontend/`), add pagination and fuzzy search to restaurant discovery, and run full multi-turn live evaluations across all 40 dataset intents.

---

## 5. Honest Limitations

- **Implemented & verified:** Hardened FastAPI backend, SQLite FK/uniqueness integrity, server-side diet/allergen enforcement, `1..100` cart bounds, transactional checkout/cancellation, provider-independent orchestrator, `GeminiProvider`, CLI (`--model`, preflight, cart summaries), 272 mocked tests, and 10/10 controlled live smoke test.
- **Not implemented (future scope):** Frontend UI (`frontend/` placeholder), real payment gateway or delivery tracking, public RBAC-protected order-status endpoints, restaurant listing pagination, fuzzy/typo-tolerant search, and production-grade deployment (HTTPS, rate limiting, external RDBMS, secret manager).
- **Evidence boundary:** Automated tests use mocked LLMs and disposable SQLite DBs; live evaluation harnesses intentionally hard-block real checkout/cancellation via `EvalReadOnlyOrderClient`.
