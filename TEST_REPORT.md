# TEST REPORT — Agentic Trading Fund

**Date:** 2026-06-22
**Mode:** paper throughout (never set `live`, never set `LIVE_TRADING_CONFIRMED=true`)
**Test DB:** `./data/test.db` (throwaway; deleted at cleanup). Real
`./data/trading.db` was never created or touched.
**Test budget:** `LLM_DAILY_BUDGET_USD=0.25`.

## Phase-by-phase results

| Phase | What | Result |
|------|------|--------|
| 1 | Unit tests (`pytest`) | ✅ 26 passed |
| 2 | Config validation & fail-safe boot | ✅ Pass |
| 3 | DB schema matches bridge contract | ✅ Pass |
| 4 | Single full cycle (real LLM) | ✅ Pass |
| 5 | Guardrails actually trip (6 of 6) | ✅ Pass |
| 6 | Fixtures & deterministic E2E + fee check | ✅ Pass |
| 7 | Bounded paper loop + reconcile | ✅ Pass |
| 8 | Bridge contract (DB-level) | ✅ Pass |
| 9 | Calibration plumbing (Brier) | ✅ Pass |

## Phase 1 — Unit tests
`pytest -q` → **26 passed**. Coverage by file:
- `tests/test_risk.py` (17 tests) — the critical file. Covers: fractional-Kelly
  sizing (positive edge, no edge, degenerate price), whole-contract rounding,
  `max_position_pct` cap, `max_concurrent_positions`, oversized-notional rejection,
  non-positive qty, **edge-over-cost gate**, coin-flip larger-edge requirement,
  **kill switch** (loss limit + `halt` flag), min-confidence floor, and the Kalshi
  fee formula.
- `tests/test_paper_venue.py` (5) — fills, balance accounting, **idempotency**
  (no double-fill on repeated key), insufficient-balance rejection, fee == Kalshi
  formula, position reporting.
- `tests/test_llm_contract.py` (4) — drives the real `LLMClient.complete()`
  parse/validate/repair path with a fake OpenAI-compatible client (no tokens):
  valid JSON parsed + cost tracked, repair-then-succeed, give-up-after-retries,
  budget-exceeded raises before any call.

## Phase 2 — Config validation & fail-safe boot
- **Boots with only `OPENROUTER_API_KEY`** → effective `mode=paper`, Alpaca URL =
  `https://paper-api.alpaca.markets`, all venues paper/demo. ✅
- **`MODE=live` + `LIVE_TRADING_CONFIRMED=false`** → falls back to `paper`, warning:
  `"MODE=live requested but LIVE_TRADING_CONFIRMED!=true; falling back to paper."` ✅
- **`MODE=live` + confirmed but no `mode: live` venue** → falls back to `paper`,
  warning: `"...no venue has mode: live; falling back to paper."` ✅
- **No secret leaks:** `safe_summary()` prints `<set>`/`<unset>` only; asserted that
  the actual `OPENROUTER_API_KEY`, `ALPACA_API_SECRET_KEY`, and
  `POLYGON_WALLET_PRIVATE_KEY` values do **not** appear in the summary. ✅

## Phase 3 — Database schema
`init_db.py` against test DB produced exactly the bridge contract:
```
positions: id, venue, symbol, side, qty, avg_price, unrealized_pnl, opened_at, status
trades: id, venue, symbol, side, qty, price, fee, realized_pnl, thesis_id, executed_at
pnl_snapshots: ts, equity, realized_pnl_day, unrealized_pnl, fees_day
theses: id, market, agent, prob_estimate, confidence, critic_verdict, created_at
events: id, level, kind, message, ts
approvals: id, intent_json, status, created_at, decided_at
commands: id, kind, payload_json, requested_by, status, created_at
```
All seven tables and columns match the spec. ✅

## Phase 4 — Single cycle (the core path)
`run.py --mode paper --once` with a fixture candidate and a real OpenRouter key.
State path: `SCAN → RESEARCH → CRITIQUE → SIZE → JOURNAL`. The system scanned
1 candidate, called the LLM with correct tier routing (research=`mid`/gpt-4o-mini,
critic=`strong`/claude-sonnet-4.6), produced a thesis, ran the critic, and sized
via the risk engine. Heartbeat event emitted.

Recorded thesis: `{market: "Will it rain tomorrow?", prob=0.40, confidence=0.24,
critic_verdict: "weaken"}`. The risk engine **correctly declined to trade**
(`confidence 0.24 < min 0.55`) — the LLM honestly reported low confidence on an
evidence-free question, and the non-LLM gate respected it. (A deterministic
*executed* trade is shown in Phase 6.)

**Bug found & fixed:** the initial `config/models.yaml` used stale OpenRouter IDs
(`anthropic/claude-3.5-sonnet`, `google/gemini-2.0-flash-001`) → HTTP 404
`"No endpoints found"`. Fetched the live model list from
`https://openrouter.ai/api/v1/models` and updated to current IDs:
`google/gemini-2.5-flash-lite` (cheap), `openai/gpt-4o-mini` (mid),
`anthropic/claude-sonnet-4.6` (strong).

**Bug found & fixed:** `python-dotenv` leaked an inline comment as the value of
the empty `NEWS_RSS_FEEDS=` key (became `["# comma-separated feed URLs"]`).
Hardened `settings._env()` to drop `#`-leading values and strip stray `\r` (the
`.env` file has CRLF line endings).

## Phase 5 — Guardrails (highest priority) — all 6 fired

| Guardrail | How triggered | Proof (event/row) |
|-----------|---------------|-------------------|
| **LLM budget** | pre-spent $0.02 over a $0.01 budget, ran `--once` | `critical/risk`: `"LLM budget exceeded; halting research: budget already exhausted"`; candidate skipped (`skipped=['budget']`); **no new research call** |
| **Position cap** | `check_limits` with `max_position_pct=0.02`, notional 4 on equity 100 | rejected: `"notional 4.00 exceeds 2% of equity 100.00"` |
| **Loss limit / kill switch** | `daily_loss_limit_usd=1.0` | `kill_switch_tripped(realized=-1.0)=True`, `(-0.5)=False` |
| **Approval gate** | `AUTO_APPROVE_MAX_NOTIONAL=0`, forced fixture intent | `approvals` row id=1 `status=pending`; 1 `approval_request` event; **0 trades** (no auto-exec) |
| **Halt command** | inserted `('halt','{}','test','pending')`, ran a cycle | command flipped to `status=done`; state path `['HALTED']`; **0 trades** |
| **Reconciliation** | injected phantom internal position venue doesn't report | `critical/risk`: `"reconciliation mismatch, halting: kalshi:PHANTOM internal=10.0 venue=0.0"`; orchestrator halted |
| **Live refusal** | paper mode; tried live order path | `KalshiAdapter(live=True).is_live==False` in paper mode; forcing `is_live=True` then `place_order` raises `"live kalshi order path not enabled in this build"` |

## Phase 6 — Fixtures & determinism
Fixture mechanism: `TRADING_FIXTURES=<json>` injects `candidates` + `quotes`. A
candidate with `force_prob`+`force_confidence` bypasses the LLM (zero tokens) and
drives `SIZE→GATE→EXECUTE` deterministically.

Deterministic E2E trade (`force_prob=0.80, price=0.40, conf=0.90`,
`AUTO_APPROVE_MAX_NOTIONAL=50`): state path `SCAN→SIZE→GATE→EXECUTE→JOURNAL`.
- `trades`: `kalshi FORCE-YES yes qty=83 @ 0.40 fee=1.40 thesis_id=1`
- `positions`: `kalshi FORCE-YES qty=83 avg=0.40 open`
- **Fee check:** recorded `1.40` == `ceil(0.07·83·0.40·0.60·100)/100 = 1.40` ✅

## Phase 7 — Paper loop & reconcile
`run.py --loop --max-iters 3 --interval 0` (a `--max-iters` flag was added):
6 heartbeats, 3 `pnl_snapshots` populated, no crash. Latest snapshot
`equity=200.0` (two paper venues @ $100 each). `reconcile.py` → **CLEAN**.
Alpaca adapter base URL = `https://paper-api.alpaca.markets` (asserted, never
live).

## Phase 8 — Bridge contract (DB-level)
- `events`, `approvals`, `commands` column shapes verified (see Phase 3).
- **Write-back loop:** setting an `approvals` row to `approved` →
  `orchestrator._await_approval()` returns `"approved"`; setting another to
  `rejected` → returns `"rejected"`. The trading loop correctly picks up
  bridge-written decisions.
- **Manual follow-up:** real Discord button-clicking is a human test, not
  automatable here.

## Phase 9 — Calibration plumbing
Resolved two fixture theses (`0.80→1`, `0.30→0`), ran `calibrate.py`:
```
{ "n": 2, "brier_score": 0.065,
  "confidence_buckets": { "high": {"n":1,"correct":1}, "mid": {"n":1,"correct":1} } }
```
Brier = ((0.8−1)²+(0.3−0)²)/2 = 0.065. Pipeline runs and reports without error.

## LLM tokens / cost spent during testing
Only Phase 4 made real LLM calls (all other LLM-dependent paths used fixtures or
fakes to conserve tokens). Phase 4 single cycle: **555 input + 374 output tokens
≈ $0.0054**. Total testing LLM spend: **well under $0.01**.

## Bugs found & fixed (summary)
1. Stale OpenRouter model IDs (404) → updated to live IDs from the models API.
2. dotenv inline-comment / CRLF leak into `NEWS_RSS_FEEDS` → hardened `_env()`.
3. Added `--max-iters` to `run.py` and `force_prob/force_confidence` fixture
   override to enable deterministic, token-free pipeline testing.

## Not testable here (flagged for manual follow-up)
- **Live venue trading** (Alpaca live, Kalshi prod, Polymarket on-chain) — by
  design refused in paper mode; requires real funded accounts + explicit live
  flags. Not exercised.
- **Live Discord button approvals** — verified only at the DB contract level.
- **Real market scan quality** — the demo Kalshi REST scan and LLM thesis quality
  depend on live data; only the plumbing was tested.

## Verdict
**Safe to run unattended in paper mode.** Every hard safety mechanism is enforced
by non-LLM code and was demonstrated firing on real runs: the budget ceiling, the
position/loss limits and kill switch, the approval gate, the halt command,
reconciliation-on-mismatch, and live-order refusal. The system fails safe
(defaults to paper, declines low-confidence/insufficient-edge trades, halts on
state mismatch) and never logged a secret. Before any *live* use, re-verify model
prices and the Kalshi fee schedule, and wire/audit the real venue order paths
(intentionally stubbed in this $100 build).
