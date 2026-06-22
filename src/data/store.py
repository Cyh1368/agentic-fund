"""SQLite access layer — the shared schema the Discord bridge also reads.

Schema MUST match the build spec exactly.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = {
    "positions": """
        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            venue TEXT, symbol TEXT, side TEXT, qty REAL,
            avg_price REAL, unrealized_pnl REAL,
            opened_at TEXT, status TEXT
        )""",
    "trades": """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            venue TEXT, symbol TEXT, side TEXT, qty REAL,
            price REAL, fee REAL, realized_pnl REAL,
            thesis_id INTEGER, executed_at TEXT
        )""",
    "pnl_snapshots": """
        CREATE TABLE IF NOT EXISTS pnl_snapshots (
            ts TEXT, equity REAL, realized_pnl_day REAL,
            unrealized_pnl REAL, fees_day REAL
        )""",
    "theses": """
        CREATE TABLE IF NOT EXISTS theses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            market TEXT, agent TEXT, prob_estimate REAL,
            confidence REAL, critic_verdict TEXT, created_at TEXT
        )""",
    "events": """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            level TEXT, kind TEXT, message TEXT, ts TEXT
        )""",
    "approvals": """
        CREATE TABLE IF NOT EXISTS approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            intent_json TEXT, status TEXT,
            created_at TEXT, decided_at TEXT, decided_reason TEXT
        )""",
    "commands": """
        CREATE TABLE IF NOT EXISTS commands (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT, payload_json TEXT, requested_by TEXT,
            status TEXT, created_at TEXT
        )""",
    # internal bookkeeping (not part of the bridge contract)
    "llm_spend": """
        CREATE TABLE IF NOT EXISTS llm_spend (
            day TEXT PRIMARY KEY, cost_usd REAL,
            tokens_in INTEGER, tokens_out INTEGER
        )""",
    "twitter_spend": """
        CREATE TABLE IF NOT EXISTS twitter_spend (
            day TEXT PRIMARY KEY, reads INTEGER, cost_usd REAL
        )""",
    # Per-market memory: track an event over time instead of re-researching it
    # from scratch. We compare the current observation to the last one to find
    # *changes* (price moves, new info) — the change is the edge signal.
    "tracked_events": """
        CREATE TABLE IF NOT EXISTS tracked_events (
            venue TEXT, symbol TEXT, market TEXT,
            first_seen TEXT, last_seen TEXT, updates INTEGER,
            last_price REAL, last_info_hash TEXT,
            last_prob REAL, last_conf REAL, last_research_ts TEXT,
            last_decision TEXT, last_reason TEXT,
            PRIMARY KEY (venue, symbol)
        )""",
    "thesis_outcomes": """
        CREATE TABLE IF NOT EXISTS thesis_outcomes (
            thesis_id INTEGER PRIMARY KEY, outcome INTEGER, resolved_at TEXT
        )""",
    # Durable key/value runtime state so the agent resumes after a restart
    # (e.g. it stays halted if the kill switch tripped before it stopped).
    "agent_state": """
        CREATE TABLE IF NOT EXISTS agent_state (
            key TEXT PRIMARY KEY, value TEXT, updated_at TEXT
        )""",
    # Full structured audit trail: one row per action/decision/rejection,
    # with the reasoning behind it captured in detail_json.
    "decision_log": """
        CREATE TABLE IF NOT EXISTS decision_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, cycle TEXT, stage TEXT, action TEXT,
            symbol TEXT, thesis_id INTEGER, reason TEXT, detail_json TEXT
        )""",
    # LLM-generated plain-English narratives of WHY the agent decided what it
    # did, keyed by thesis. Generated on demand by the dashboard and cached
    # here so we don't re-spend tokens on every page refresh. `sig` is the id
    # of the last decision row covered, so the cache invalidates when new
    # decisions arrive for the thesis (e.g. after settlement).
    "explanations": """
        CREATE TABLE IF NOT EXISTS explanations (
            thesis_id INTEGER PRIMARY KEY,
            text TEXT, model TEXT, sig INTEGER, created_at TEXT
        )""",
    # Exact prompt/context handed to each LLM agent on every invocation, so an
    # operator can inspect what any agent was "thinking with" at any time.
    "agent_contexts": """
        CREATE TABLE IF NOT EXISTS agent_contexts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, cycle TEXT, agent TEXT, symbol TEXT,
            thesis_id INTEGER, messages_json TEXT
        )""",
}

# Tables that form the Discord bridge contract.
BRIDGE_TABLES = [
    "positions", "trades", "pnl_snapshots",
    "theses", "events", "approvals", "commands",
]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


class Store:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def init_db(self) -> None:
        with self.conn() as c:
            for ddl in SCHEMA.values():
                c.execute(ddl)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a DB was first created (idempotent)."""
        wanted = {"tracked_events": [("last_decision", "TEXT"), ("last_reason", "TEXT")],
                  "approvals": [("decided_reason", "TEXT")]}
        for table, cols in wanted.items():
            have = set(self.table_columns(table))
            with self.conn() as c:
                for name, typ in cols:
                    if name not in have:
                        c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")

    # ---- events ----
    def emit_event(self, level: str, kind: str, message: str) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO events(level,kind,message,ts) VALUES(?,?,?,?)",
                (level, kind, message, _now()),
            )
            return cur.lastrowid

    # ---- durable runtime state ----
    def get_state(self, key: str, default=None):
        with self.conn() as c:
            r = c.execute("SELECT value FROM agent_state WHERE key=?", (key,)).fetchone()
            return json.loads(r["value"]) if r else default

    def set_state(self, key: str, value) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO agent_state(key,value,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, json.dumps(value), _now()),
            )

    # ---- learning / outcomes ----
    def latest_thesis_id_for_symbol(self, symbol: str) -> Optional[int]:
        """Most recent thesis behind any trade on this symbol (links a
        resolved market back to the thesis that took the position)."""
        with self.conn() as c:
            r = c.execute(
                "SELECT thesis_id FROM trades WHERE symbol=? AND thesis_id IS NOT NULL "
                "ORDER BY id DESC LIMIT 1", (symbol,)).fetchone()
            return r["thesis_id"] if r else None

    def thesis_pnl(self) -> list[dict]:
        """Realized P&L per thesis (market, verdict, summed realized_pnl)."""
        with self.conn() as c:
            rows = c.execute(
                "SELECT t.id, t.market, t.confidence, t.critic_verdict, "
                "       COALESCE(SUM(tr.realized_pnl),0) AS pnl, COUNT(tr.id) AS n_trades "
                "FROM theses t JOIN trades tr ON tr.thesis_id=t.id "
                "GROUP BY t.id HAVING n_trades>0 ORDER BY t.id"
            ).fetchall()
            return [dict(r) for r in rows]

    def symbol_pnl(self) -> list[dict]:
        """Realized P&L per symbol from closed trades (realized_pnl != 0).

        This is the raw material for strategy-level learning: which markets the
        desk has actually made or lost money on."""
        with self.conn() as c:
            rows = c.execute(
                "SELECT symbol, COALESCE(SUM(realized_pnl),0) AS pnl, COUNT(*) AS n, "
                "SUM(CASE WHEN realized_pnl>0 THEN 1 ELSE 0 END) AS wins, "
                "SUM(CASE WHEN realized_pnl<0 THEN 1 ELSE 0 END) AS losses "
                "FROM trades WHERE realized_pnl IS NOT NULL AND realized_pnl != 0 "
                "GROUP BY symbol ORDER BY pnl DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def predicted_edges(self) -> dict:
        """thesis_id -> predicted edge (from the SIZE decision), for comparing
        what the agent expected to make against what it actually made."""
        out: dict[int, float] = {}
        with self.conn() as c:
            rows = c.execute(
                "SELECT thesis_id, detail_json FROM decision_log "
                "WHERE action='sized' AND thesis_id IS NOT NULL ORDER BY id"
            ).fetchall()
        for r in rows:
            try:
                out[r["thesis_id"]] = float(json.loads(r["detail_json"]).get("edge", 0.0))
            except Exception:  # noqa: BLE001
                continue
        return out

    # ---- decision trail ----
    def log_decision(self, stage: str, action: str, *, symbol: str = "",
                     thesis_id: Optional[int] = None, reason: str = "",
                     detail: Optional[dict] = None, cycle: str = "") -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO decision_log(ts,cycle,stage,action,symbol,thesis_id,reason,detail_json)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (_now(), cycle, stage, action, symbol, thesis_id, reason,
                 json.dumps(detail or {})),
            )
            return cur.lastrowid

    def recent_decisions(self, limit: int = 300, symbol: Optional[str] = None,
                         after_id: int = 0) -> list[dict]:
        q = "SELECT * FROM decision_log WHERE id>?"
        args: list[Any] = [after_id]
        if symbol:
            q += " AND symbol=?"; args.append(symbol)
        q += " ORDER BY id DESC LIMIT ?"; args.append(limit)
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def all_decisions(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM decision_log ORDER BY id").fetchall()]

    def decisions_for_thesis(self, thesis_id: int) -> list[dict]:
        """The full decision trail for one thesis, oldest first."""
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM decision_log WHERE thesis_id=? ORDER BY id",
                (thesis_id,)).fetchall()]

    def decisions_for_symbol(self, symbol: str, limit: int = 0) -> list[dict]:
        """The full decision trail for one symbol, oldest first.

        limit=0 returns the entire history; a positive limit returns the most
        recent `limit` rows (still in chronological order)."""
        with self.conn() as c:
            if limit and limit > 0:
                rows = c.execute(
                    "SELECT * FROM (SELECT * FROM decision_log WHERE symbol=? "
                    "ORDER BY id DESC LIMIT ?) ORDER BY id", (symbol, limit)).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM decision_log WHERE symbol=? ORDER BY id",
                    (symbol,)).fetchall()
            return [dict(r) for r in rows]

    def trades_for_symbol(self, symbol: str) -> list[dict]:
        """All executed trades for a symbol, oldest first (entries + settlements)."""
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM trades WHERE symbol=? ORDER BY id",
                (symbol,)).fetchall()]

    # ---- agent contexts (the exact prompt each agent was given) ----
    def log_agent_context(self, agent: str, messages: list, *, symbol: str = "",
                          thesis_id=None, cycle: str = "", keep: int = 400) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO agent_contexts(ts,cycle,agent,symbol,thesis_id,messages_json)"
                " VALUES(?,?,?,?,?,?)",
                (_now(), cycle, agent, symbol, thesis_id, json.dumps(messages)),
            )
            # bounded retention: drop the oldest beyond `keep`
            c.execute(
                "DELETE FROM agent_contexts WHERE id <= "
                "(SELECT MAX(id) FROM agent_contexts) - ?", (keep,))
            return cur.lastrowid

    def recent_agent_contexts(self, limit: int = 60, agent: Optional[str] = None,
                              symbol: Optional[str] = None) -> list[dict]:
        """Lightweight index (no message bodies) of recent agent invocations."""
        q = ("SELECT id, ts, cycle, agent, symbol, thesis_id FROM agent_contexts")
        clauses, args = [], []
        if agent:
            clauses.append("agent=?"); args.append(agent)
        if symbol:
            clauses.append("symbol=?"); args.append(symbol)
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY id DESC LIMIT ?"; args.append(limit)
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def get_agent_context(self, ctx_id: int) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM agent_contexts WHERE id=?", (ctx_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            try:
                d["messages"] = json.loads(d.pop("messages_json") or "[]")
            except Exception:  # noqa: BLE001
                d["messages"] = []
            return d

    # ---- LLM explanations (dashboard-generated narratives) ----
    def get_explanation(self, thesis_id: int) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM explanations WHERE thesis_id=?",
                          (thesis_id,)).fetchone()
            return dict(r) if r else None

    def set_explanation(self, thesis_id: int, text: str, model: str, sig: int) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO explanations(thesis_id,text,model,sig,created_at)"
                " VALUES(?,?,?,?,?)"
                " ON CONFLICT(thesis_id) DO UPDATE SET"
                " text=excluded.text, model=excluded.model, sig=excluded.sig,"
                " created_at=excluded.created_at",
                (thesis_id, text, model, sig, _now()),
            )

    def heartbeat(self, message: str = "loop alive") -> None:
        self.emit_event("info", "heartbeat", message)

    def events(self, kind: Optional[str] = None, level: Optional[str] = None) -> list[dict]:
        q = "SELECT * FROM events"
        clauses, args = [], []
        if kind:
            clauses.append("kind=?"); args.append(kind)
        if level:
            clauses.append("level=?"); args.append(level)
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY id"
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def recent_events(self, limit: int = 200, after_id: int = 0) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM events WHERE id>? ORDER BY id DESC LIMIT ?",
                (after_id, limit)).fetchall()]

    # ---- theses ----
    def add_thesis(self, market, agent, prob, confidence, verdict) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO theses(market,agent,prob_estimate,confidence,critic_verdict,created_at)"
                " VALUES(?,?,?,?,?,?)",
                (market, agent, prob, confidence, verdict, _now()),
            )
            return cur.lastrowid

    def set_thesis_outcome(self, thesis_id: int, outcome: int) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO thesis_outcomes(thesis_id,outcome,resolved_at) VALUES(?,?,?)",
                (thesis_id, outcome, _now()),
            )

    def get_thesis(self, thesis_id: int) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM theses WHERE id=?", (thesis_id,)).fetchone()
            return dict(r) if r else None

    def get_thesis_outcome(self, thesis_id: int) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM thesis_outcomes WHERE thesis_id=?",
                          (thesis_id,)).fetchone()
            return dict(r) if r else None

    def theses_with_outcomes(self) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT t.id, t.market, t.prob_estimate, t.confidence, o.outcome "
                "FROM theses t JOIN thesis_outcomes o ON t.id=o.thesis_id"
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- trades / positions ----
    def trade_exists(self, idempotency_key: str) -> bool:
        # idempotency key is stored in events; trades table has no column for it,
        # so we track via a deterministic event marker.
        with self.conn() as c:
            r = c.execute(
                "SELECT 1 FROM events WHERE kind='fill' AND message LIKE ?",
                (f"%idemp={idempotency_key}%",),
            ).fetchone()
            return r is not None

    def recent_trades(self, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def record_trade(self, order, thesis_id, realized_pnl=0.0) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO trades(venue,symbol,side,qty,price,fee,realized_pnl,thesis_id,executed_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (order.venue, order.symbol, order.side, order.qty, order.price,
                 order.fee, realized_pnl, thesis_id, _now()),
            )
            return cur.lastrowid

    def upsert_position(self, venue, symbol, side, qty, avg_price) -> None:
        with self.conn() as c:
            r = c.execute(
                "SELECT id,qty,avg_price FROM positions WHERE venue=? AND symbol=? AND status='open'",
                (venue, symbol),
            ).fetchone()
            if r:
                new_qty = r["qty"] + qty
                if new_qty <= 0:
                    c.execute("UPDATE positions SET qty=0,status='closed' WHERE id=?", (r["id"],))
                else:
                    new_avg = (r["qty"] * r["avg_price"] + qty * avg_price) / new_qty
                    c.execute("UPDATE positions SET qty=?,avg_price=? WHERE id=?",
                              (new_qty, new_avg, r["id"]))
            else:
                c.execute(
                    "INSERT INTO positions(venue,symbol,side,qty,avg_price,unrealized_pnl,opened_at,status)"
                    " VALUES(?,?,?,?,?,?,?,'open')",
                    (venue, symbol, side, qty, avg_price, 0.0, _now()),
                )

    def open_positions(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM positions WHERE status='open'").fetchall()]

    def add_position_raw(self, venue, symbol, side, qty, avg_price) -> int:
        """Insert a position directly (used by tests/reconcile fixtures)."""
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO positions(venue,symbol,side,qty,avg_price,unrealized_pnl,opened_at,status)"
                " VALUES(?,?,?,?,?,?,?,'open')",
                (venue, symbol, side, qty, avg_price, 0.0, _now()),
            )
            return cur.lastrowid

    # ---- pnl ----
    def snapshot_pnl(self, equity, realized_day, unrealized, fees_day) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO pnl_snapshots(ts,equity,realized_pnl_day,unrealized_pnl,fees_day)"
                " VALUES(?,?,?,?,?)",
                (_now(), equity, realized_day, unrealized, fees_day),
            )

    def latest_pnl(self) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM pnl_snapshots ORDER BY rowid DESC LIMIT 1").fetchone()
            return dict(r) if r else None

    def recent_theses(self, limit: int = 30) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM theses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def realized_pnl_today(self) -> float:
        with self.conn() as c:
            r = c.execute(
                "SELECT COALESCE(SUM(realized_pnl),0) AS s FROM trades WHERE executed_at LIKE ?",
                (f"{_today()}%",),
            ).fetchone()
            return float(r["s"])

    def fees_today(self) -> float:
        with self.conn() as c:
            r = c.execute(
                "SELECT COALESCE(SUM(fee),0) AS s FROM trades WHERE executed_at LIKE ?",
                (f"{_today()}%",),
            ).fetchone()
            return float(r["s"])

    # ---- approvals ----
    def add_approval(self, intent_json: str) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO approvals(intent_json,status,created_at,decided_at)"
                " VALUES(?,?,?,NULL)",
                (intent_json, "pending", _now()),
            )
            return cur.lastrowid

    def get_approval(self, approval_id: int) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
            return dict(r) if r else None

    def pending_approvals(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM approvals WHERE status='pending' ORDER BY id").fetchall()]

    def approved_approvals(self) -> list[dict]:
        """Approvals an operator cleared but that haven't been executed yet.

        These are acted on directly each cycle (independent of whether the
        original candidate resurfaces in the scan), then marked 'consumed'.
        """
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM approvals WHERE status='approved' ORDER BY id").fetchall()]

    def latest_approval_for(self, symbol: str) -> Optional[dict]:
        """Most recent approval row whose intent targets `symbol`.

        Lets the loop reuse a standing human decision instead of filing a new
        approval request every cycle (which would spam the bridge and mean an
        operator's 'approve' is never acted on).
        """
        with self.conn() as c:
            r = c.execute(
                'SELECT * FROM approvals WHERE intent_json LIKE ? ORDER BY id DESC LIMIT 1',
                (f'%"symbol":"{symbol}"%',),
            ).fetchone()
            return dict(r) if r else None

    def set_approval_status(self, approval_id: int, status: str,
                            reason: str | None = None) -> None:
        with self.conn() as c:
            if reason is not None:
                c.execute("UPDATE approvals SET status=?,decided_at=?,decided_reason=? WHERE id=?",
                          (status, _now(), reason, approval_id))
            else:
                c.execute("UPDATE approvals SET status=?,decided_at=? WHERE id=?",
                          (status, _now(), approval_id))

    def rejected_approvals(self, limit: int = 20) -> list[dict]:
        """Most recent operator-rejected trade proposals (with any reason given),
        newest first — the signal for learning what the operator won't accept."""
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM approvals WHERE status='rejected' "
                "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    # ---- commands ----
    def pending_commands(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM commands WHERE status='pending' ORDER BY id").fetchall()]

    def add_command(self, kind, payload: dict, requested_by="system") -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO commands(kind,payload_json,requested_by,status,created_at)"
                " VALUES(?,?,?,?,?)",
                (kind, json.dumps(payload), requested_by, "pending", _now()),
            )
            return cur.lastrowid

    def set_command_status(self, cmd_id: int, status: str) -> None:
        with self.conn() as c:
            c.execute("UPDATE commands SET status=? WHERE id=?", (status, cmd_id))

    # ---- llm spend ----
    def add_llm_spend(self, cost_usd: float, tokens_in: int, tokens_out: int) -> None:
        day = _today()
        with self.conn() as c:
            c.execute(
                "INSERT INTO llm_spend(day,cost_usd,tokens_in,tokens_out) VALUES(?,?,?,?) "
                "ON CONFLICT(day) DO UPDATE SET "
                "cost_usd=cost_usd+excluded.cost_usd, "
                "tokens_in=tokens_in+excluded.tokens_in, "
                "tokens_out=tokens_out+excluded.tokens_out",
                (day, cost_usd, tokens_in, tokens_out),
            )

    def llm_spend_today(self) -> dict:
        with self.conn() as c:
            r = c.execute("SELECT * FROM llm_spend WHERE day=?", (_today(),)).fetchone()
            if not r:
                return {"day": _today(), "cost_usd": 0.0, "tokens_in": 0, "tokens_out": 0}
            return dict(r)

    # ---- twitter spend (twitterapi.io bills per post returned) ----
    def add_twitter_spend(self, reads: int, cost_usd: float) -> None:
        day = _today()
        with self.conn() as c:
            c.execute(
                "INSERT INTO twitter_spend(day,reads,cost_usd) VALUES(?,?,?) "
                "ON CONFLICT(day) DO UPDATE SET "
                "reads=reads+excluded.reads, cost_usd=cost_usd+excluded.cost_usd",
                (day, reads, cost_usd),
            )

    def twitter_spend_today(self) -> dict:
        with self.conn() as c:
            r = c.execute("SELECT * FROM twitter_spend WHERE day=?", (_today(),)).fetchone()
            if not r:
                return {"day": _today(), "reads": 0, "cost_usd": 0.0}
            return dict(r)

    # ---- tracked events (per-market memory) ----
    def get_tracked(self, venue: str, symbol: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM tracked_events WHERE venue=? AND symbol=?",
                          (venue, symbol)).fetchone()
            return dict(r) if r else None

    def track_seen(self, venue: str, symbol: str, market: str,
                   price: float, info_hash: str) -> None:
        """Record the current observation of a market (price + info fingerprint).
        Inserts on first sight, otherwise bumps last_seen/price/hash + update count."""
        with self.conn() as c:
            c.execute(
                "INSERT INTO tracked_events(venue,symbol,market,first_seen,last_seen,"
                "updates,last_price,last_info_hash) VALUES(?,?,?,?,?,1,?,?) "
                "ON CONFLICT(venue,symbol) DO UPDATE SET "
                "last_seen=excluded.last_seen, last_price=excluded.last_price, "
                "last_info_hash=excluded.last_info_hash, updates=updates+1, "
                "market=excluded.market",
                (venue, symbol, market, _now(), _now(), price, info_hash),
            )

    def track_research(self, venue: str, symbol: str, prob: float, conf: float) -> None:
        """Record the result of an actual research pass (so we know our last view)."""
        with self.conn() as c:
            c.execute(
                "UPDATE tracked_events SET last_prob=?, last_conf=?, last_research_ts=? "
                "WHERE venue=? AND symbol=?",
                (prob, conf, _now(), venue, symbol),
            )

    def track_decision(self, venue: str, symbol: str, decision: str, reason: str) -> None:
        """Remember the disposition of the last evaluation (e.g. rejected + why),
        so a re-evaluation knows it looked at this before and what it concluded."""
        with self.conn() as c:
            c.execute(
                "UPDATE tracked_events SET last_decision=?, last_reason=? "
                "WHERE venue=? AND symbol=?",
                (decision, reason, venue, symbol),
            )

    def tracked_events(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM tracked_events ORDER BY last_seen DESC").fetchall()]

    def table_columns(self, table: str) -> list[str]:
        with self.conn() as c:
            return [r["name"] for r in c.execute(f"PRAGMA table_info({table})").fetchall()]
