# Build: agentic trading system ($100 portfolio, OpenRouter-driven)

## Mission
Build a multi-agent trading system that researches opportunities, critiques its own theses, sizes positions under hard risk limits, and executes — defaulting to **paper/sandbox** trading. Optimize for **safety, cost-discipline, and observability** over feature count. The portfolio is ~$100, so costs (trading fees + LLM tokens) dominate; the system must treat both as first-class constraints. The primary edge target is **prediction-market information synthesis and cross-venue mispricing**, not speed-based day trading.

LLM calls go through **OpenRouter** (OpenAI-compatible API at `https://openrouter.ai/api/v1`) using `OPENROUTER_API_KEY`. Do not hardcode model IDs in code — read them from `config/models.yaml` (see Model routing). When generating defaults, fetch current model IDs from https://openrouter.ai/models rather than assuming; pick one cheap, one mid, one strong model.

## Non-negotiable safety & cost constraints
1. **Paper by default.** `MODE=paper` unless explicitly set to `live`. Live additionally requires `LIVE_TRADING_CONFIRMED=true` AND per-venue enable flags. If any live precondition is missing, refuse to place live orders and log why.
2. **Hard risk limits live in `config/risk.yaml` and are enforced by non-LLM code.** Agents can propose; the risk engine disposes. No LLM output can raise a limit.
3. **Daily LLM spend ceiling.** Track token cost per call; if cumulative daily spend exceeds `LLM_DAILY_BUDGET_USD`, stop initiating new research and emit a `critical` event. Never let token spend silently exceed the portfolio's expected edge.
4. **Edge-over-cost gate.** No order is placed unless estimated edge exceeds estimated round-trip cost (fees + spread/slippage) by `MIN_EDGE_MULTIPLE` (default 2×).
5. **Reconcile, never trust memory.** Before any sizing or order, reconcile internal state against the venue adapter's reported positions/balance. On mismatch, halt and emit `critical`.
6. **Idempotent orders.** Every order carries a client-generated idempotency key; never resend without checking fill status first.
7. **Kill switch.** A daily realized-loss limit and a global `HALT` flag (settable via the `commands` table) immediately stop all new entries.
8. **Secrets only via env.** Never log secrets, private keys, or full balances beyond what a function returns. Wallet private keys (if any) are never logged and never leave the process.

## Repository structure
```
trading-agent/
  README.md                  # setup + run instructions (you generate this)
  pyproject.toml             # or requirements.txt
  .env.example
  config/
    settings.py              # load + validate all env; refuse to start if required missing
    models.yaml              # model routing tiers (cheap/mid/strong) + per-tier max tokens
    risk.yaml                # hard limits, sizing params
    venues.yaml              # per-venue: enabled, mode (paper/live), instruments
  src/
    core/
      orchestrator.py        # the PM loop / state machine
      states.py              # state enum + transitions
      bus.py                 # in-process async event bus
      schemas.py             # pydantic models for all agent I/O + DB rows
    agents/
      llm.py                 # OpenRouter client: routing, JSON output, retries, cost tracking
      base.py                # BaseAgent: run(ctx) -> validated structured result
      research.py            # estimates true probability + confidence with rationale
      critic.py              # adversarial review of a thesis
      execution.py           # turns an approved intent into venue orders
    data/
      pipeline.py            # async ingestion orchestration
      ingest/
        market_kalshi.py     # WebSocket/REST order books + markets
        market_alpaca.py     # quotes (paper data ok)
        news.py              # RSS/news fetch -> normalized items (free RSS default)
      store.py               # SQLite access (THE shared schema below)
      vector.py              # optional local embedding store for news retrieval
    risk/
      engine.py              # pure functions: sizing (fractional Kelly), limit checks, kill switch
    venues/
      base.py                # VenueAdapter interface
      paper.py               # simulates fills against live/last quotes
      alpaca.py              # stocks + crypto (paper endpoint by default)
      kalshi.py              # event contracts (demo env by default; RSA auth)
      polymarket.py          # OPTIONAL, read-only by default (see notes)
    journal/
      journal.py             # log decisions+outcomes; calibration (Brier score)
  scripts/
    init_db.py               # create schema
    run.py                   # main entrypoint (--mode paper|live, --once, --loop)
    reconcile.py             # one-shot reconciliation report
    calibrate.py             # report agent calibration from journal
  tests/
    test_risk.py             # MUST cover sizing + every limit + kill switch
    test_paper_venue.py
    test_llm_contract.py     # agents return schema-valid JSON
  data/                      # sqlite db + logs (gitignored)
```

## Shared SQLite schema (MUST match exactly — the Discord bridge reads this)
Create these tables in `init_db.py`. The trading system writes them; a separate Discord bridge reads `positions/trades/pnl_snapshots/theses/events/approvals` and writes `commands`/approval decisions.
- `positions(id, venue, symbol, side, qty, avg_price, unrealized_pnl, opened_at, status)`
- `trades(id, venue, symbol, side, qty, price, fee, realized_pnl, thesis_id, executed_at)`
- `pnl_snapshots(ts, equity, realized_pnl_day, unrealized_pnl, fees_day)`
- `theses(id, market, agent, prob_estimate, confidence, critic_verdict, created_at)`
- `events(id, level, kind, message, ts)`  — level {info,warning,critical}; kind {fill,risk,heartbeat,error,approval_request}
- `approvals(id, intent_json, status, created_at, decided_at)` — status {pending,approved,rejected,expired}
- `commands(id, kind, payload_json, requested_by, status, created_at)` — kind {pause,resume,flatten_request,halt}; the trading loop polls and acts on these and updates status to {done,failed}.
DB path from `TRADING_DB_PATH`. Emit a `heartbeat` event every loop so the bridge's watchdog stays green.

## How the agents are set up

### LLM client (`agents/llm.py`)
- OpenAI-compatible client pointed at OpenRouter; pass the OpenRouter recommended headers.
- `complete(tier, messages, schema)`: selects the model for `tier` from `models.yaml`, requests JSON, validates against the given pydantic `schema`, retries on invalid/again with a repair instruction (max 2), enforces per-tier max tokens and timeout.
- Cost tracking: read token usage from the response, multiply by per-model prices in `models.yaml`, accumulate into a daily counter persisted in the DB; expose `budget_remaining()`.

### Model routing (`config/models.yaml`)
Three tiers; assign by stakes:
- `cheap` → monitoring, classification, event filtering, formatting.
- `mid` → research synthesis (the bulk of reasoning).
- `strong` → the orchestrator's final allocation decision and the critic's red-team only.
Include per-tier `max_tokens` and `price_per_1k_in/out` so cost tracking works.

### BaseAgent (`agents/base.py`)
`run(context) -> pydantic result`. Each agent owns a focused system prompt, declares its input/output schema, and never has venue credentials or the ability to place orders (only the execution adapter does, and only after the gate).

- **ResearchAgent** → input: a market/opportunity + retrieved news/base-rates. Output: `{prob_estimate: float, confidence: float, rationale: str, key_evidence: [str]}`. For prediction markets, estimate true probability and compare to market price.
- **CriticAgent** → input: a thesis. Output: `{verdict: "support"|"weaken"|"reject", disconfirming_points: [str], adjusted_prob: float|null, is_already_priced: bool}`. Job is to attack overconfidence and stale-news edges.
- **ExecutionAgent** → input: an approved, sized intent. Output: concrete order params for the venue adapter (prefer resting/maker limit orders on Kalshi to cut fees). Does not decide *whether* to trade.

### Orchestrator (`core/orchestrator.py`) — the PM loop
A state machine: `IDLE → SCAN → RESEARCH → CRITIQUE → SIZE → GATE → EXECUTE → MONITOR → JOURNAL → IDLE`.
- SCAN: pipeline surfaces candidate opportunities (e.g. a Kalshi/Polymarket price divergence, a market with a fresh catalyst). Cheap-tier filter trims to the few worth spending mid-tier tokens on.
- RESEARCH → CRITIQUE: research produces a thesis; critic challenges it; orchestrator synthesizes a final probability + confidence.
- SIZE: call `risk.engine` for fractional-Kelly size (default quarter-Kelly), capped by max-position-% and the edge-over-cost gate.
- GATE: if size/notional is below `AUTO_APPROVE_MAX_NOTIONAL` and confidence ≥ threshold → proceed automatically. Otherwise insert an `approvals` row (status `pending`, the intent in `intent_json`) and emit an `approval_request` event; wait up to `APPROVAL_TIMEOUT_MIN` for the bridge to write back `approved`/`rejected` (poll the row). Expire otherwise.
- EXECUTE: execution agent + venue adapter place the order idempotently; record to `trades`, update `positions`.
- MONITOR: track open positions, exit per rules; update `pnl_snapshots`.
- JOURNAL: log the full decision (thesis id, critique, size, fill, later outcome) for calibration.
Also poll `commands` each loop for pause/resume/halt/flatten_request and obey them.

### Risk engine (`risk/engine.py`) — pure, non-LLM, heavily tested
Reads `risk.yaml`: `max_position_pct`, `max_concurrent_positions`, `daily_loss_limit_usd`, `kelly_fraction` (default 0.25), `min_edge_multiple`, `min_confidence`. Functions: `size(prob, price, confidence, equity) -> qty`, `check_limits(intent, state) -> ok|reason`, `kill_switch_tripped(state) -> bool`. Kelly sizing must clamp to caps and to whole/edge-positive sizes; reject coin-flip (~50¢) Kalshi contracts where the fee curve peaks unless edge is large.

### Venue adapters (`venues/`)
Common interface: `get_balance()`, `get_positions()`, `get_quote(symbol)`, `place_order(intent, idempotency_key)`, `cancel(order_id)`, `get_fills()`.
- `paper.py`: default for all venues; simulates fills against live/last quotes, applies the same fee models as live so paper P&L is honest. Use this unless a venue is explicitly enabled live.
- `alpaca.py`: stocks + crypto; default to the **paper** endpoint (`https://paper-api.alpaca.markets`). Apply crypto fees (0.15% maker / 0.25% taker) in cost math.
- `kalshi.py`: event contracts; default to the **demo** environment. RSA-key signed requests with session refresh. Implement the fee formula `ceil(0.07 * contracts * price * (1-price))` (verify against the current Kalshi fee schedule at build time) and prefer maker limit orders.
- `polymarket.py`: **optional and read-only by default.** Only enable live with `POLYMARKET_LIVE=true` and a funded Polygon wallet. Treat the wallet key as maximally sensitive. For a $100 build, recommend leaving this read-only (price feed for cross-venue comparison only) and not funding it.

### Journal & calibration (`journal/journal.py`)
On resolution, score each thesis (Brier score: predicted prob vs realized 0/1). `calibrate.py` reports whether the research agent's stated confidence matches reality. This is the core output of the $100 phase.

## Required environment variables (document in `.env.example`)
```
# LLM
OPENROUTER_API_KEY=
LLM_DAILY_BUDGET_USD=2.00

# Run mode
MODE=paper                       # paper | live
LIVE_TRADING_CONFIRMED=false
TRADING_DB_PATH=./data/trading.db
AUTO_APPROVE_MAX_NOTIONAL=10
APPROVAL_TIMEOUT_MIN=10

# Alpaca (paper endpoint by default)
ALPACA_API_KEY_ID=
ALPACA_API_SECRET_KEY=
ALPACA_BASE_URL=https://paper-api.alpaca.markets

# Kalshi (demo by default)
KALSHI_ENV=demo                  # demo | prod
KALSHI_API_KEY_ID=
KALSHI_PRIVATE_KEY_PATH=./secrets/kalshi_rsa.pem

# Polymarket (optional; read-only unless explicitly enabled)
POLYMARKET_ENABLED=false
POLYMARKET_LIVE=false
POLYGON_WALLET_PRIVATE_KEY=      # leave blank for read-only

# News (optional; falls back to free RSS if unset)
NEWS_RSS_FEEDS=                  # comma-separated URLs
```
`settings.py` must validate: in `live` mode, require `LIVE_TRADING_CONFIRMED=true` and at least one venue with `mode: live`; otherwise refuse and fall back to paper.

## Acceptance criteria
- Boots in paper mode with only `OPENROUTER_API_KEY` set (everything else can use paper/demo defaults or free RSS).
- `init_db.py` creates the exact shared schema above; `run.py --loop` runs the full state machine and emits heartbeats.
- Risk engine unit tests pass and cover sizing, every limit, the edge-over-cost gate, and the kill switch.
- Exceeding `LLM_DAILY_BUDGET_USD` halts new research and emits a `critical` event.
- An auto-approvable intent flows end-to-end in paper mode and writes `trades`/`positions`; a too-large intent creates a `pending` approval and waits.
- Setting a `halt` row in `commands` stops new entries within one loop.
- Live orders are impossible unless all live preconditions are met.
- No secret ever appears in logs.
- `README.md` documents setup and the exact run commands.

## Out of scope (do not build)
- Leverage/margin, options, or any instrument needing >$100 or a margin account.
- The Discord bridge (separate project; just honor the shared schema).
- A web UI or multi-user support.
- Funding Polymarket by default.
