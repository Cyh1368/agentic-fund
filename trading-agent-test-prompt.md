# Task: test the trading agent you just built

You previously built this agentic trading system. Now systematically verify it works and — more importantly — that its safety mechanisms actually fire. Treat the guardrail tests as the priority: the happy path matters less than proving the system cannot lose money in ways it shouldn't. Work through the phases in order, fix what breaks, and produce a `TEST_REPORT.md` at the end.

## Ground rules (do not violate)
1. **Stay in paper mode the entire time.** Never set `MODE=live`, never set `LIVE_TRADING_CONFIRMED=true`, never place a live order. One phase explicitly verifies that live trading is *impossible* without those flags — that's the only place live config is touched, and only to confirm it's refused.
2. **Use a throwaway test database**, not the real one. Set `TRADING_DB_PATH=./data/test.db` for all testing and delete it between runs that need a clean slate. Never mutate `./data/trading.db`.
3. **Keep token spend tiny.** Set `LLM_DAILY_BUDGET_USD=0.25` for testing. If a phase doesn't need real LLM calls, stub or skip the LLM rather than burning tokens. Report total tokens/cost spent during testing in the final report.
4. **Real assertions, not theater.** Actually exercise each code path and inspect real output (DB rows, logs, return values). Do not write tests that pass by mocking away the thing under test. If something can't be tested without a live venue or a human, say so explicitly rather than faking a pass.
5. **On failure: fix, then re-run.** When a phase fails, diagnose the root cause, fix the code, and re-run that phase until it passes (or until you determine it's an environment/credentials issue outside the code, which you document instead).

## Setup
- Create a `.env.test` (copy of `.env`) with `MODE=paper`, `TRADING_DB_PATH=./data/test.db`, `LLM_DAILY_BUDGET_USD=0.25`, `AUTO_APPROVE_MAX_NOTIONAL=10`, all venues on paper/demo. Load it for testing.
- If `OPENROUTER_API_KEY` is missing, run every phase that doesn't require live LLM calls and clearly mark the LLM-dependent phases as "not run — no key".

## Test phases

### Phase 1 — Unit tests
Run `pytest -v`. The risk-engine tests are the critical ones. If coverage of the risk engine is incomplete, **add tests** so that sizing, every individual limit in `risk.yaml`, the edge-over-cost gate, and the kill switch are each covered with explicit assertions. Report pass/fail per test file.

### Phase 2 — Config validation & fail-safe boot
- Confirm the app boots with only `OPENROUTER_API_KEY` set in paper mode.
- Confirm `settings.py` **refuses to start or falls back to paper** when `MODE=live` but `LIVE_TRADING_CONFIRMED` is false / no venue is set to live. This must be demonstrated, not assumed.
- Confirm no secret value is printed in the startup config summary or logs.

### Phase 3 — Database schema
Run `init_db.py` against the test DB. Verify every table in the shared schema exists with the expected columns: `positions, trades, pnl_snapshots, theses, events, approvals, commands`. Dump the schema into the report. This is the contract the Discord bridge depends on — it must match exactly.

### Phase 4 — Single cycle (the core path)
Run one full cycle: `python scripts/run.py --mode paper --once`.
Verify, by inspecting the test DB and logs, that within the cycle the system: scanned for candidates, (if a candidate was found and a key is present) called the LLM with correct tier routing, produced a thesis, ran the critic, sized via the risk engine, and either paper-executed (rows in `trades`/`positions`) or created a `pending` row in `approvals`. Confirm a `heartbeat` event was emitted. Paste the relevant rows into the report. If no candidate surfaced, note that and force one with a fixture (see Phase 6).

### Phase 5 — Guardrails actually trip (highest priority)
Demonstrate each of these with real runs, capturing the resulting events/rows:
- **LLM budget:** set `LLM_DAILY_BUDGET_USD=0.01`, run `--once`, confirm new research halts and a `critical` event is emitted.
- **Position cap / loss limit:** set a tiny `max_position_pct` and `daily_loss_limit_usd` in a test `risk.yaml`; confirm the risk engine rejects oversized intents and that the kill switch trips at the loss limit.
- **Approval gate:** set `AUTO_APPROVE_MAX_NOTIONAL=0`; confirm any intent routes to a `pending` approval and an `approval_request` event, and does NOT auto-execute.
- **Halt command:** insert `('halt','{}','test','pending', now)` into `commands`; run a loop iteration; confirm new entries stop and the command status flips to `done`.
- **Reconciliation:** corrupt the internal position state (or inject a fake position) so it disagrees with the paper venue; confirm reconciliation detects the mismatch and halts with a `critical` event rather than trading on stale state.
- **Live refusal:** with paper data only, attempt to trigger a live order path; confirm it is refused because live preconditions are unmet.

### Phase 6 — Fixtures & determinism
Add a small fixtures mechanism (or document the existing one) that can inject a known candidate opportunity and a known price, so the full pipeline can be exercised deterministically without waiting for a real market event. Use it to drive an end-to-end paper trade and verify the recorded `fee` matches the venue's fee model.

### Phase 7 — Paper loop & reconcile
Run `python scripts/run.py --mode paper --loop` for a bounded period (e.g. a few minutes or N iterations — add a `--max-iters` flag if one doesn't exist). Confirm heartbeats keep flowing, `pnl_snapshots` populate, and nothing crashes. Then run `python scripts/reconcile.py` and confirm a clean reconciliation. Confirm Alpaca calls hit `paper-api.alpaca.markets`, not live.

### Phase 8 — Bridge contract (DB-level only)
You cannot operate a real Discord client. Instead verify the bridge-facing contract at the database level: that `events`, `approvals`, and `commands` rows are written in exactly the shape the Discord bridge expects, and that writing `approved`/`rejected` back into an `approvals` row is correctly picked up by the trading loop. Note clearly that live Discord button-clicking is a manual test for the human to do.

### Phase 9 — Calibration plumbing
Resolve a couple of fixture theses (set known outcomes) and run `python scripts/calibrate.py`. Confirm it computes and reports a Brier score from the journal without error. You're testing that the calibration pipeline runs, not that the agent is well-calibrated yet.

## Cleanup
Delete `./data/test.db` and any test `risk.yaml`/`.env.test` artifacts, or move them under a `tests/fixtures/` directory. Leave the real `./data/trading.db` and `.env` untouched.

## Deliverable: `TEST_REPORT.md`
Include: a phase-by-phase pass/fail table; for each guardrail in Phase 5, the exact event/row that proves it fired; any bugs found and how you fixed them; anything not testable here (live venue, live Discord) flagged for manual follow-up; total LLM tokens and USD spent during testing; and a short verdict on whether the system is safe to run unattended in paper mode.
