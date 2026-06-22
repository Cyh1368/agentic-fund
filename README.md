# Agentic Trading Fund (~$100, OpenRouter-driven)

A multi-agent trading system that researches prediction-market opportunities,
red-teams its own theses, sizes positions under **hard, non-LLM risk limits**,
and executes — **paper/sandbox by default**. Built for safety, cost-discipline,
and observability on a tiny portfolio where fees and LLM tokens dominate.

LLM calls go through **OpenRouter** (`https://openrouter.ai/api/v1`). Model IDs
are read from `config/models.yaml`, never hardcoded.

## Data sources (all free)
- **Kalshi market data** — public REST (`api.elections.kalshi.com`, demo fallback),
  no auth needed to read. Yes bid/ask → mid price + spread. Drives mispricing
  candidates and seeds the Kalshi quote cache each cycle (`refresh_quotes`).
- **Polymarket market data** — public Gamma API (`gamma-api.polymarket.com`),
  no auth. Binary markets normalised to a YES probability; read-only price feed
  for cross-venue arbitrage vs. Kalshi.
- **News** — free RSS (Reuters/BBC by default, override via `NEWS_RSS_FEEDS`).
  Headlines are keyword-matched per market; the best match becomes the catalyst.
- **Alpaca** — crypto/stock quotes via the paper data API (needs free paper creds).
- **Twitter (twitterapi.io)** — `src/data/ingest/twitter.py`: `search_tweets`,
  `get_user_tweets`, `get_data_cost_report`. Auth (`X-API-Key`) and cursor paging
  are handled internally. **Billed per post returned (~$0.00015/read)**, so
  `max_results` is hard-capped at 100 (default 25), only the needed pages are
  fetched, and a session cost meter logs running reads/USD on every call. Set
  `TWITTERAPI_IO_KEY` in `.env`. When `TWITTER_ENABLED=true`, the scan enriches
  the most relevant candidates (news-backed first, capped at
  `TWITTER_MAX_CANDIDATES`) with recent tweets, under a persisted
  `TWITTER_DAILY_BUDGET_USD` cap; spend is recorded to the store + decision trail.

Feeds refresh at the start of every cycle (best-effort; a down feed leaves the
last-known/fixture quotes untouched) and flow into decisions: prices set the
market-implied probability the research agent argues against, the catalyst feeds
the research/critic prompts, and the two venues' prices are differenced to find
arbitrage. Set `auto_pair: true` in `config/arbitrage.yaml` to let the live feeds
propose equivalent Kalshi/Polymarket markets by title overlap.

## Edges the agent looks for
- **Single-market mispricing** (LLM): research estimates the *true* probability of
  an event vs. its market-implied price, driven by news catalysts; the critic
  red-teams it; trades the gap when edge clears the cost gate.
- **Cross-venue arbitrage** (deterministic, no LLM): the same binary event quoted
  on two venues (e.g. Kalshi vs. Polymarket) at different YES prices. Buys YES on
  the cheaper venue and NO on the dearer one to lock `(p_high − p_low) − fees`
  regardless of outcome. Equivalent markets come from `config/arbitrage.yaml`
  (explicit pairs) or a title-overlap heuristic. Sized by `risk.engine.arbitrage`.
  A fully-tradable lock can auto-approve; if a leg sits on a read-only/unfunded
  venue (Polymarket here), the tradable leg executes and the other is surfaced as
  a **manual leg** for operator approval. Learns from outcomes like any thesis.

## Safety model (enforced by code, not the LLM)
- **Paper by default.** `MODE=paper` unless explicitly `live`. Live also requires
  `LIVE_TRADING_CONFIRMED=true` and at least one venue with `mode: live`. Missing
  any precondition → falls back to paper and logs why.
- **Hard limits in `config/risk.yaml`**, enforced by `src/risk/engine.py` (pure
  functions). No LLM output can raise a limit.
- **Daily LLM budget** (`LLM_DAILY_BUDGET_USD`): research halts + `critical`
  event when exceeded.
- **Edge-over-cost gate**: no order unless estimated edge ≥ `min_edge_multiple` ×
  round-trip cost (fees + spread). Coin-flip (~0.50) contracts need a larger edge.
- **Reconcile before sizing**: internal state vs venue-reported positions; mismatch
  → halt + `critical`.
- **Idempotent orders**, **kill switch** (daily loss limit + `halt` command),
  **secrets only via env** (never logged).

## Setup
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in OPENROUTER_API_KEY (everything else optional)
python scripts/init_db.py   # create the shared SQLite schema
```
Boots in paper mode with only `OPENROUTER_API_KEY` set; all venues default to
paper/demo and news falls back to free RSS.

## Run
```bash
python scripts/run.py --mode paper --once                 # single cycle
python scripts/run.py --mode paper --loop --max-iters 10  # bounded loop
python scripts/run.py --mode paper --loop                 # continuous
python scripts/reconcile.py                               # reconciliation report
python scripts/calibrate.py                               # Brier-score calibration
pytest -v                                                 # unit tests
```

## Architecture
- `config/` — `settings.py` (env validation + fail-safe live→paper fallback),
  `models.yaml` (cheap/mid/strong tiers), `risk.yaml`, `venues.yaml`.
- `src/core/` — `orchestrator.py` (state machine
  `IDLE→SCAN→RESEARCH→CRITIQUE→SIZE→GATE→EXECUTE→MONITOR→JOURNAL`), `states.py`,
  `bus.py`, `schemas.py`.
- `src/agents/` — `llm.py` (OpenRouter client: routing, JSON validation/repair,
  cost tracking), `research.py`, `critic.py`, `execution.py`.
- `src/risk/engine.py` — fractional-Kelly sizing, limit checks, kill switch.
- `src/venues/` — `paper.py` (default; honest fees), `alpaca.py` (paper endpoint),
  `kalshi.py` (demo env, real fee formula), `polymarket.py` (read-only).
- `src/data/` — `store.py` (shared schema), `pipeline.py` (+fixtures), `ingest/`.
- `src/journal/journal.py` — Brier-score calibration.

## Model routing
Tiers in `config/models.yaml`: `cheap` (filtering/formatting), `mid` (research),
`strong` (critic red-team + final allocation). Each tier has `max_tokens` and
`price_per_1k_in/out` so spend is tracked per call. Verify IDs/prices against
https://openrouter.ai/models before live use.

## Fixtures (deterministic testing)
Set `TRADING_FIXTURES=/path/to/fixtures.json` to inject known candidates/quotes.
A candidate may include `force_prob` + `force_confidence` to bypass the LLM and
exercise the size→gate→execute path deterministically. See
`tests/fixtures/*.json`.

## Discord bridge contract
This system only writes/reads the shared SQLite tables (`positions, trades,
pnl_snapshots, theses, events, approvals, commands`). The Discord bridge is a
separate project; it reads those tables and writes `commands` /
approval decisions back. A `heartbeat` event is emitted every loop.

## Out of scope
Leverage/margin/options, the Discord bridge itself, web UI, funding Polymarket.
