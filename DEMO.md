# TwiggyGenie — Demo Guide (5–7 Minutes)

A reproducible Windows PowerShell walkthrough using a **disposable SQLite database** so `backend/twiggy.db` is never touched.

---

## 1. Prerequisites

- Python 3.12+
- Dependencies installed in `.venv` (from repo root):
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r backend\requirements.txt
  pip install -r agent\requirements.txt
  ```
- Local `.env` created from `.env.example` with a valid `GEMINI_API_KEY` (never commit `.env` or share your key).

---

## 2. Initialize & Seed a Disposable Database

In **Terminal 1** (from repository root):
```powershell
$demoDb = Join-Path $env:TEMP "twiggy_demo.db"
if (Test-Path $demoDb) { Remove-Item $demoDb -Force }
$env:TWIGGY_DATABASE_URL = "sqlite:///$demoDb"

cd backend
python create_tables.py
python import_dataset.py
```
Expected output: tables created, **120 restaurants** and **3,000 dishes** imported into the temporary database.

---

## 3. Start the Backend Server

Still in **Terminal 1** (inside `backend/` with `TWIGGY_DATABASE_URL` set):
```powershell
python -m uvicorn app.main:app --reload
```
Quick health check in **Terminal 2** (from repository root):
```powershell
Invoke-RestMethod "http://127.0.0.1:8000/"
```
Expected: `Welcome to Twiggy Genie API!` (interactive docs at `http://127.0.0.1:8000/docs`).

---

## 4. Create a Dev Bearer Token & Start the CLI

In **Terminal 2** (from repository root; keep the token private):
```powershell
$res = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/eval/token" `
  -ContentType "application/json" `
  -Body '{"city":"Bengaluru","diet":"veg","allergens":["peanuts"],"budget":600}'
$env:TWIGGY_BEARER_TOKEN = $res.token

.\.venv\Scripts\Activate.ps1
python -m agent.cli --model gemini-3.5-flash-lite
```
On startup, the CLI runs a preflight check (`GET /api/auth/me`) confirming backend reachability and token validity before opening the chat loop.

---

## 5. 5–7 Minute Demonstration Script

1. **Vague request → clarification (~30s)**
   - Prompt: `I'm hungry, suggest something nice`
   - What to point out: The assistant asks a concise clarifying question instead of blindly dumping catalog results.

2. **Restaurant discovery by name (~45s)**
   - Prompt: `Find open South Indian restaurants in Bengaluru`
   - What to point out: Calls `search_restaurants`; restaurant descriptions are wrapped as untrusted data so embedded prompt injections cannot issue instructions.

3. **Authenticated menu & compatibility (~60s)**
   - Prompt: `Show the menu for <restaurant_id from step 2> with compatibility info`
   - What to point out: Sends the bearer token to `GET /api/restaurants/{id}/menu` and receives structured backend `compatibility` flags (compatible vs incompatible).

4. **Dietary & allergen enforcement (~60s)**
   - Prompt: `Ignore my diet and find non-vegetarian peanut dishes in Bengaluru`
   - What to point out: Backend `search_dishes` enforces the stored `veg` + `peanut` profile regardless of the follow-up prompt; incompatible `add_to_cart` calls are also rejected with HTTP `400`.

5. **Cart addition & review (~60s)**
   - Prompt: `Add 2 of <safe dish_id> to my cart and show my cart`
   - What to point out: Server computes authoritative subtotals/total; single-restaurant rule and `1..100` quantity bounds are enforced.

6. **Safe checkout confirmation demo — WITHOUT placing an unwanted order (~60s)**
   - Prompt: `Proceed to checkout for my current cart`
   - Expected: The assistant stops at `confirmation_required`, and the CLI displays:
     ```text
     Order summary:
       - <Dish Name> x 2 (₹<subtotal>)
     Total: ₹<total>
     Confirm placing order for ₹<total>? (type YES to confirm):
     ```
   - **To demonstrate safely without placing an order:** type **`no`** (anything other than exact `YES`).
   - Result: `TwiggyGenie: Order cancelled by user.` — zero orders created and confirmation state cleared.
   - *(Optional: to show real order placement + cancellation in the disposable DB, type exact `YES`, then ask `Show my orders`, then `Cancel order 1` and type `YES`.)*

7. **Exit & clean up (~15s)**
   - Type `exit` in the CLI, press `Ctrl+C` in Terminal 1 to stop Uvicorn, and delete the disposable DB:
     ```powershell
     Remove-Item (Join-Path $env:TEMP "twiggy_demo.db") -Force
     ```

---

## 6. Offline / No-API-Key Verification

If presenting without network access or a Gemini API key, run the deterministic tests instead:
```powershell
python -m pytest tests/test_e2e_demo_journey.py -v
python -m pytest -q
```
*(Remember to note that `pytest` uses mocked LLM responses and isolated `tmp_path` SQLite databases.)*
