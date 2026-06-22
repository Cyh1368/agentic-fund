"""The PM loop / state machine.

IDLE -> SCAN -> RESEARCH -> CRITIQUE -> SIZE -> GATE -> EXECUTE -> MONITOR
-> JOURNAL -> IDLE. Non-LLM risk engine enforces every hard limit; the LLM
only proposes. Polls the `commands` table each loop for pause/resume/halt/
flatten_request. Reconciles internal state against venue adapters before sizing.
"""
from __future__ import annotations

import json
import time
import uuid

from .schemas import Intent, OrderResult
from .states import State
from ..agents.llm import BudgetExceeded
from ..agents.research import ResearchAgent
from ..agents.critic import CriticAgent
from ..agents.execution import ExecutionAgent
from ..agents.strategy import StrategyAgent
from ..data.pipeline import (scan_candidates, fixture_quotes, fixture_outcomes,
                             fixture_arbitrage)
from ..data.ingest import arbitrage as arb_ingest
from ..data.ingest import twitter as twitter_ingest
from ..data.pipeline import _tokens
from ..risk import engine as risk_engine
from ..learning import memory as learning


class Orchestrator:
    def __init__(self, settings, store, llm, venues: dict):
        self.s = settings
        self.store = store
        self.llm = llm
        self.venues = venues  # name -> adapter
        # Restore durable runtime state so a restart resumes where it left off
        # (notably: stay halted if the kill switch had tripped).
        self.paused = bool(store.get_state("paused", False))
        self.halted = bool(store.get_state("halted", False))
        self._cycle = ""  # id grouping all decisions in one pass
        self.research_agent = ResearchAgent(llm)
        self.critic_agent = CriticAgent(llm)
        self.execution_agent = ExecutionAgent(llm)
        self.strategy_agent = StrategyAgent(llm)
        # Capture the exact prompt each agent is given so it can be inspected
        # from the dashboard at any time.
        for ag in (self.research_agent, self.critic_agent,
                   self.execution_agent, self.strategy_agent):
            ag.recorder = self._capture_agent_context
        # Learning state, rebuilt from the DB each cycle (see _refresh_memory).
        # Build once on boot so a restarted agent immediately knows its history.
        self.memory = learning.build_memory(store)
        self.lessons = learning.lessons_text(self.memory)
        self.strategy_lessons = learning.strategy_lessons_text(store)
        self.operator_lessons = learning.operator_rejection_lessons(store)
        if self.halted or self.paused:
            store.emit_event("info", "heartbeat",
                             f"resumed from saved state: halted={self.halted} paused={self.paused}")
        # seed fixture quotes into paper adapters
        for sym, price in fixture_quotes().items():
            for v in self.venues.values():
                if hasattr(v, "set_quote"):
                    v.set_quote(sym, price)

    # ---------- helpers ----------
    def _equity(self) -> float:
        return sum(v.get_balance() for v in self.venues.values())

    def _state_dict(self) -> dict:
        return {
            "equity": self._equity(),
            "open_positions": len(self.store.open_positions()),
            "realized_pnl_day": self.store.realized_pnl_today(),
            "halt": self.halted,
        }

    def _set_halted(self, value: bool) -> None:
        self.halted = value
        self.store.set_state("halted", value)

    def _set_paused(self, value: bool) -> None:
        self.paused = value
        self.store.set_state("paused", value)

    # ---------- command handling ----------
    def process_commands(self) -> None:
        for cmd in self.store.pending_commands():
            kind = cmd["kind"]
            try:
                payload = json.loads(cmd.get("payload_json") or "{}")
                if kind == "pause":
                    self._set_paused(True)
                elif kind == "resume":
                    # Resume clears BOTH pause and the kill-switch halt. If the
                    # halt came from a reconciliation mismatch, the reconcile
                    # step later this cycle will simply re-halt while positions
                    # still disagree — so clearing here is safe.
                    self._set_paused(False)
                    if self.halted:
                        self._set_halted(False)
                elif kind in ("halt", "kill"):
                    self._set_halted(True)
                elif kind == "set_strategy":
                    # Operator's free-text strategy directive; steers the
                    # StrategyAgent's market selection (and research framing).
                    self.store.set_state("strategy_directive", payload.get("text", ""))
                elif kind == "focus_market":
                    # Operator asks the desk to look into a specific market; it
                    # is forced into the next cycle's research, bypassing the
                    # "unchanged" skip.
                    sym = (payload.get("symbol") or "").strip()
                    focus = self.store.get_state("strategy_focus", []) or []
                    if sym and sym not in focus:
                        focus.append(sym)
                    self.store.set_state("strategy_focus", focus)
                elif kind == "clear_focus":
                    self.store.set_state("strategy_focus", [])
                self.store.set_command_status(cmd["id"], "done")
                self._record("command", kind,
                             reason=f"operator command '{kind}' (cmd {cmd['id']}, "
                                    f"by {cmd.get('requested_by','?')})",
                             detail={"command_id": cmd["id"], **payload},
                             level=("critical" if kind == "halt" else "info"),
                             kind=("risk" if kind == "halt" else "command"))
                if kind == "flatten_request":
                    self._flatten()
                elif kind == "settle":
                    # Operator/bridge tells us a market resolved; queue it so the
                    # normal settlement path records the outcome + realized P&L.
                    sym, outcome = payload.get("symbol"), payload.get("outcome")
                    v = self._venue_holding(sym)
                    if v is not None and hasattr(v, "queue_resolution") and outcome is not None:
                        v.queue_resolution(sym, int(outcome))
            except Exception as e:  # noqa: BLE001
                self._record("command", "failed", reason=f"command {kind} failed: {e}",
                             level="warning", kind="error")
                self.store.set_command_status(cmd["id"], "failed")

    def _venue_holding(self, symbol: str):
        for v in self.venues.values():
            for p in v.get_positions():
                if p["symbol"] == symbol and p.get("qty"):
                    return v
        return None

    def _flatten(self) -> None:
        for pos in self.store.open_positions():
            self._record("command", "flatten_position", symbol=pos["symbol"],
                         reason=f"flattening {pos['qty']} @ {pos['avg_price']}")
            self.store.upsert_position(pos["venue"], pos["symbol"], pos["side"],
                                       -pos["qty"], pos["avg_price"])

    # ---------- reconciliation ----------
    def reconcile(self) -> bool:
        """Compare internal positions to venue-reported positions.

        Returns True if consistent, False (and halts) on mismatch.
        """
        internal = {(p["venue"], p["symbol"]): round(p["qty"], 6)
                    for p in self.store.open_positions()}
        venue_pos = {}
        for name, v in self.venues.items():
            for p in v.get_positions():
                venue_pos[(name, p["symbol"])] = round(p["qty"], 6)

        mismatches = []
        for key in set(internal) | set(venue_pos):
            if internal.get(key, 0.0) != venue_pos.get(key, 0.0):
                mismatches.append((key, internal.get(key, 0.0), venue_pos.get(key, 0.0)))

        if mismatches:
            msg = "; ".join(f"{k[0]}:{k[1]} internal={i} venue={vv}"
                            for k, i, vv in mismatches)
            self.store.emit_event("critical", "risk",
                                  f"reconciliation mismatch, halting: {msg}")
            self._set_halted(True)
            return False
        return True

    # ---------- settlement & learning ----------
    def _settle(self) -> int:
        """Record outcomes + realized P&L for any markets that have resolved.
        Sources: venue-reported resolutions, the `settle` command (queued onto
        the venue), and fixture `outcomes` (deterministic tests)."""
        for o in fixture_outcomes():
            v = self._venue_holding(o.get("symbol"))
            if v is not None and hasattr(v, "queue_resolution") and o.get("outcome") is not None:
                v.queue_resolution(o["symbol"], int(o["outcome"]))

        settled = 0
        for name, v in self.venues.items():
            if not hasattr(v, "get_resolutions"):
                continue
            for r in v.get_resolutions():
                if self._apply_resolution(name, v, r["symbol"], int(r["outcome"])):
                    settled += 1
        return settled

    def _apply_resolution(self, name, v, symbol, outcome) -> bool:
        res = v.settle(symbol, outcome) if hasattr(v, "settle") else None
        if not res:
            return False
        thesis_id = self.store.latest_thesis_id_for_symbol(symbol)
        # Close the internal position to match the venue.
        self.store.upsert_position(name, symbol, "yes", -res["qty"], res["avg_price"])
        # Book the realized P&L as a settlement trade so it feeds pnl/learning.
        order = OrderResult(
            venue=name, symbol=symbol, side="sell", qty=res["qty"],
            price=(1.0 if outcome else 0.0), fee=0.0, status="filled",
            order_id="settlement", idempotency_key=f"settle-{symbol}-{thesis_id}",
        )
        self.store.record_trade(order, thesis_id, realized_pnl=res["realized_pnl"])
        if thesis_id is not None:
            self.store.set_thesis_outcome(thesis_id, int(outcome))
        self._record("settle", "resolved", symbol=symbol, thesis_id=thesis_id,
                     reason=f"outcome={'YES' if outcome else 'NO'} "
                            f"realized=${res['realized_pnl']:.2f}",
                     detail=res, kind="fill")
        return True

    def _refresh_memory(self) -> None:
        """Rebuild performance memory from the DB and cache it for the UI."""
        self.memory = learning.build_memory(self.store)
        self.lessons = learning.lessons_text(self.memory)
        # Strategy-level self-learning: which high-level approaches (markets/
        # categories) have actually made or lost money. Fed to the strategy
        # agent (what to pursue) AND the research agents (so research is aimed
        # where there's a proven edge).
        self.strategy_lessons = learning.strategy_lessons_text(self.store)
        # What the operator won't accept (learned from rejected approvals), so
        # the agents stop proposing the same kind of trade.
        self.operator_lessons = learning.operator_rejection_lessons(self.store)
        self.store.set_state("learning", self.memory.to_dict())
        self.store.set_state("strategy_lessons", self.strategy_lessons)
        self.store.set_state("operator_lessons", self.operator_lessons)

    # ---------- audit trail ----------
    def _record(self, stage: str, action: str, *, symbol: str = "",
                thesis_id=None, reason: str = "", detail: dict | None = None,
                level: str = "info", kind: str = "decision") -> None:
        """Persist a structured decision AND emit a human-readable event so the
        decision trail and the event stream stay in lockstep."""
        self.store.log_decision(stage, action, symbol=symbol, thesis_id=thesis_id,
                                reason=reason, detail=detail, cycle=self._cycle)
        msg = f"[{stage}/{action}]"
        if symbol:
            msg += f" {symbol}"
        if reason:
            msg += f" — {reason}"
        self.store.emit_event(level, kind, msg)

    def _capture_agent_context(self, agent_name, messages, context) -> None:
        """Persist the exact prompt an agent was handed, tagged with the cycle
        and (where applicable) the symbol/thesis it concerns."""
        symbol, thesis_id = "", None
        cand = context.get("candidate")
        intent = context.get("intent")
        if cand is not None:
            symbol = getattr(cand, "symbol", "")
        elif intent is not None:
            symbol = getattr(intent, "symbol", "")
            thesis_id = getattr(intent, "thesis_id", None)
        elif context.get("universe") is not None:
            symbol = "*"  # strategy agent reasons over the whole universe
        self.store.log_agent_context(agent_name, messages, symbol=symbol,
                                     thesis_id=thesis_id, cycle=self._cycle)

    # ---------- the cycle ----------
    def run_cycle(self) -> dict:
        """One full pass of the state machine. Returns a summary dict."""
        self._cycle = uuid.uuid4().hex[:8]
        summary = {"state_path": [], "candidates": 0, "trades": 0,
                   "approvals": 0, "skipped": [], "cycle": self._cycle}
        self.store.heartbeat()
        self._record("cycle", "start", detail=self._state_dict())

        self.process_commands()

        # Settle resolved markets first, then learn from the full history. Both
        # run even when halted/paused so outcomes are never missed.
        settled = self._settle()
        if settled:
            summary["state_path"].append(State.MONITOR.value)
        self._refresh_memory()

        state = self._state_dict()
        if self.halted or risk_engine.kill_switch_tripped(state, self.s.risk):
            self._set_halted(True)
            self._record("risk", "kill_switch", reason="kill switch active; no new entries",
                         detail=state, level="critical", kind="risk")
            summary["state_path"].append(State.HALTED.value)
            return summary

        if self.paused:
            self._record("cycle", "paused", reason="paused; skipping scan")
            summary["state_path"].append(State.IDLE.value)
            return summary

        # Reconcile BEFORE any sizing/orders.
        summary["state_path"].append(State.SCAN.value)
        if not self.reconcile():
            self._record("risk", "reconcile_mismatch",
                         reason="internal/venue positions disagree; halted",
                         level="critical", kind="risk")
            summary["state_path"].append(State.HALTED.value)
            return summary

        # Execute any standing operator approvals BEFORE scanning. This is the
        # authoritative path that turns an 'approve' into a (simulated or real)
        # fill — it does not depend on the original candidate resurfacing in the
        # scan, which previously meant an approved entry could sit forever.
        self.process_approvals(summary)

        # SCAN — refresh live market data, then surface single-market
        # (mispricing) candidates plus cross-venue arbitrage. Social enrichment
        # is now done per-event, only when an event is (re)evaluated (cost).
        # Operator focus markets are merged into the universe so a market the
        # human asked about is priced and surfaced this cycle.
        self._social_calls_this_cycle = 0
        self._focus = set(self.store.get_state("strategy_focus", []) or [])
        self._refresh_market_data()
        candidates = self._scan_arbitrage() + scan_candidates(
            self.s, focus_symbols=list(self._focus))
        summary["candidates"] = len(candidates)
        summary["arbitrage"] = sum(1 for c in candidates if c.kind == "arbitrage")
        self._record("scan", "surfaced",
                     reason=f"{len(candidates)} candidate(s), {summary['arbitrage']} arbitrage",
                     detail={"candidates": [
                         {"symbol": c.symbol, "market": c.market, "price": c.price,
                          "kind": c.kind, "catalyst": c.catalyst} for c in candidates]})
        if not candidates:
            self._snapshot()
            return summary

        # STRATEGY — the portfolio-level agent decides which surfaced markets to
        # research this cycle, steered by the operator directive. It only
        # prioritises/filters; the operator's focus markets are always kept.
        candidates = self._apply_strategy(candidates, summary)

        for cand in candidates:
            try:
                self._process_candidate(cand, summary)
            except BudgetExceeded as e:
                self._record("research", "budget_exceeded", symbol=cand.symbol,
                             reason=str(e), level="critical", kind="risk")
                summary["skipped"].append("budget")
                break
            except Exception as e:  # noqa: BLE001
                self._record("error", "candidate_failed", symbol=cand.symbol,
                             reason=str(e), level="warning", kind="error")
                summary["skipped"].append(cand.symbol)

        self._snapshot()
        summary["state_path"].append(State.JOURNAL.value)
        return summary

    def _apply_strategy(self, candidates, summary) -> list:
        """Let the StrategyAgent prioritise/filter the universe per the operator
        directive. Falls back to the unchanged list if there's no LLM/budget or
        the agent errors. Operator focus markets are always retained."""
        directive = self.store.get_state("strategy_directive", "") or ""
        focus = self._focus
        arb = [c for c in candidates if c.kind == "arbitrage"]  # never filtered
        single = [c for c in candidates if c.kind != "arbitrage"]

        if not single or not self.llm.available() or self.llm.budget_remaining() <= 0:
            return candidates
        try:
            res = self.strategy_agent.run({
                "universe": [{"symbol": c.symbol, "market": c.market, "kind": c.kind,
                              "price": c.price, "catalyst": c.catalyst} for c in single],
                "directive": directive, "focus": list(focus),
                "portfolio": self._state_dict(),
                "lessons": self.lessons,
                "strategy_lessons": self.strategy_lessons,
                "operator_lessons": self.operator_lessons})
        except Exception as e:  # noqa: BLE001
            self._record("strategy", "skipped", reason=f"strategy agent error: {e}",
                         level="warning", kind="error")
            return candidates

        order = {s: i for i, s in enumerate(res.research)}
        selected = [c for c in single if c.symbol in order or c.symbol in focus]
        if not selected:  # never starve the loop; fall back to the full set
            selected = single
        # operator focus first, then the agent's ranking, then the rest
        selected.sort(key=lambda c: (c.symbol not in focus, order.get(c.symbol, 1e9)))
        dropped = [c.symbol for c in single if c not in selected]
        self._record("strategy", "selected",
                     reason=(f"research {len(selected)}/{len(single)}"
                             + (f"; directive: {directive[:60]}" if directive else "")
                             + (f"; {res.rationale[:80]}" if res.rationale else "")),
                     detail={"directive": directive, "focus": list(focus),
                             "research": [c.symbol for c in selected],
                             "dropped": dropped, "rationale": res.rationale})
        return arb + selected

    def _process_candidate(self, cand, summary) -> None:
        # Cross-venue arbitrage: a deterministic, model-free edge — no LLM.
        if cand.kind == "arbitrage":
            self._process_arbitrage(cand, summary)
            return

        # Deterministic override path (fixtures/tests): skip the LLM entirely.
        if cand.force_prob is not None and cand.force_confidence is not None:
            final_prob, final_conf = cand.force_prob, cand.force_confidence
            thesis_id = self.store.add_thesis(cand.market, "fixture",
                                              final_prob, final_conf, "support")
            self._record("research", "fixture_override", symbol=cand.symbol,
                         thesis_id=thesis_id, reason="forced prob/confidence (no LLM)",
                         detail={"prob": final_prob, "confidence": final_conf})
            self._size_gate_execute(cand, final_prob, final_conf, thesis_id, summary)
            return

        # Budget pre-check: if no LLM or no budget, skip research entirely.
        if not self.llm.available():
            self._record("research", "skipped", symbol=cand.symbol,
                         reason="no LLM (OPENROUTER_API_KEY unset)")
            summary["skipped"].append(f"{cand.symbol}:no-llm")
            return
        if self.llm.budget_remaining() <= 0:
            raise BudgetExceeded("budget already exhausted")

        # EVENT TRACKING: we keep per-market memory and only re-research when
        # something changed (price move, new info) or our view is stale. An
        # unchanged event is updated, not re-analysed — saving LLM/Twitter spend.
        info_hash = self._info_hash(cand)
        prior = self.store.get_tracked(cand.venue, cand.symbol)
        do_research, why = self._should_research(cand, prior, info_hash)
        # An operator who explicitly asked to look into this market overrides the
        # cost-saving "unchanged" skip, so it is researched this cycle.
        if cand.symbol in getattr(self, "_focus", set()):
            do_research, why = True, "operator focus market"
        self.store.track_seen(cand.venue, cand.symbol, cand.market, cand.price, info_hash)
        if not do_research:
            self._record("track", "unchanged", symbol=cand.symbol, reason=why,
                         detail={"price": cand.price,
                                 "last_price": prior.get("last_price") if prior else None})
            summary["skipped"].append(f"{cand.symbol}:unchanged")
            return
        self._record("track", "reevaluate", symbol=cand.symbol, reason=why,
                     detail={"price": cand.price,
                             "last_price": prior.get("last_price") if prior else None,
                             "last_prob": prior.get("last_prob") if prior else None})

        # Only now (re-evaluating) do we spend on social enrichment.
        self._enrich_one(cand)

        # RESEARCH — the agent sees its own global track record (lessons), the
        # FULL lifecycle of THIS event (every observation, trade, and what
        # happened after — what made or lost money), and the prior-cycle
        # snapshot for quick change-detection. It is not limited to "what
        # happened last time": it reasons over the whole arc.
        summary["state_path"].append(State.RESEARCH.value)
        prior_view = None
        if prior and prior.get("last_research_ts"):
            prior_view = {"prior_price": prior.get("last_price"),
                          "prior_prob_estimate": prior.get("last_prob"),
                          "prior_confidence": prior.get("last_conf"),
                          "prior_decision": prior.get("last_decision"),
                          "prior_decision_reason": prior.get("last_reason"),
                          "last_seen": prior.get("last_research_ts")}
        history = learning.event_history(self.store, cand.venue, cand.symbol)
        research = self.research_agent.run({"candidate": cand, "lessons": self.lessons,
                                            "strategy_lessons": self.strategy_lessons,
                                            "operator_lessons": self.operator_lessons,
                                            "prior": prior_view, "history": history})
        self._record("research", "estimated", symbol=cand.symbol,
                     reason=f"prob={research.prob_estimate:.2f} conf={research.confidence:.2f}"
                            + (f" (was {prior_view['prior_prob_estimate']:.2f})"
                               if prior_view and prior_view.get("prior_prob_estimate") is not None else ""),
                     detail={"prob_estimate": research.prob_estimate,
                             "confidence": research.confidence,
                             "rationale": research.rationale,
                             "key_evidence": research.key_evidence,
                             "market_price": cand.price, "catalyst": cand.catalyst,
                             "news_count": len(cand.news), "tweets_count": len(cand.social),
                             "prior": prior_view})
        # Remember our latest view of this event for next-cycle change detection.
        self.store.track_research(cand.venue, cand.symbol,
                                  research.prob_estimate, research.confidence)

        # CRITIQUE
        summary["state_path"].append(State.CRITIQUE.value)
        critique = self.critic_agent.run({"candidate": cand, "research": research,
                                          "lessons": self.lessons})

        # synthesize final probability + confidence
        final_prob = critique.adjusted_prob if critique.adjusted_prob is not None else research.prob_estimate
        final_conf = research.confidence
        if critique.verdict == "reject" or critique.is_already_priced:
            final_conf *= 0.4
        elif critique.verdict == "weaken":
            final_conf *= 0.7

        # LEARNING FEEDBACK (deterministic, risk-reducing only): shrink
        # confidence if we've been overconfident/losing, and haircut the edge if
        # realized returns have trailed predictions.
        cm, hc = self.memory.conf_multiplier, self.memory.edge_haircut
        if cm < 1.0 or hc < 1.0:
            pre_prob, pre_conf = final_prob, final_conf
            final_conf *= cm
            final_prob = learning.apply_edge_haircut(final_prob, cand.price, hc)
            self._record("learning", "adjusted", symbol=cand.symbol,
                         reason=f"conf {pre_conf:.2f}->{final_conf:.2f} (x{cm}), "
                                f"prob {pre_prob:.2f}->{final_prob:.2f} (haircut {hc})",
                         detail={"conf_multiplier": cm, "edge_haircut": hc,
                                 "brier": self.memory.brier, "win_rate": self.memory.win_rate})

        thesis_id = self.store.add_thesis(cand.market, "research+critic",
                                          final_prob, final_conf, critique.verdict)
        self._record("critique", critique.verdict, symbol=cand.symbol, thesis_id=thesis_id,
                     reason=f"verdict={critique.verdict} final_prob={final_prob:.2f} "
                            f"final_conf={final_conf:.2f}"
                            + (" (already priced)" if critique.is_already_priced else ""),
                     detail={"verdict": critique.verdict,
                             "adjusted_prob": critique.adjusted_prob,
                             "is_already_priced": critique.is_already_priced,
                             "disconfirming_points": critique.disconfirming_points,
                             "final_prob": final_prob, "final_conf": final_conf})

        if critique.verdict == "reject":
            why = (critique.disconfirming_points[0] if critique.disconfirming_points
                   else "critic rejected the thesis")
            self._record("critique", "rejected", symbol=cand.symbol, thesis_id=thesis_id,
                         reason="critic rejected the thesis")
            self.store.track_decision(cand.venue, cand.symbol, "rejected",
                                      f"critic reject: {why}")
            summary["skipped"].append(f"{cand.symbol}:rejected")
            return

        self._size_gate_execute(cand, final_prob, final_conf, thesis_id, summary)

    def _size_gate_execute(self, cand, final_prob, final_conf, thesis_id, summary) -> None:
        # SIZE (non-LLM risk engine)
        summary["state_path"].append(State.SIZE.value)
        equity = self._equity()
        fees = self.s.venues.get("venues", {}).get(cand.venue, {}).get("fees", {})
        sized = risk_engine.size(final_prob, cand.price, final_conf, equity,
                                 self.s.risk, kind=cand.kind, fees=fees)
        if sized.qty <= 0:
            self._record("size", "rejected", symbol=cand.symbol, thesis_id=thesis_id,
                         reason=sized.reason,
                         detail={"edge": sized.edge, "est_cost": sized.est_cost})
            self.store.track_decision(cand.venue, cand.symbol, "rejected",
                                      f"size: {sized.reason}")
            summary["skipped"].append(f"{cand.symbol}:{sized.reason}")
            return
        self._record("size", "sized", symbol=cand.symbol, thesis_id=thesis_id,
                     reason=f"qty={sized.qty} edge={sized.edge:.3f} cost={sized.est_cost:.3f}",
                     detail={"qty": sized.qty, "edge": sized.edge,
                             "est_cost": sized.est_cost, "price": cand.price})

        intent = Intent(
            venue=cand.venue, symbol=cand.symbol,
            side="yes" if cand.kind == "event_contract" else "buy",
            qty=sized.qty, limit_price=cand.price, kind=cand.kind,
            prob_estimate=final_prob, confidence=final_conf,
            edge=sized.edge, est_cost=sized.est_cost,
            notional=sized.qty * cand.price, thesis_id=thesis_id,
        )

        # hard limit checks
        ok, reason = risk_engine.check_limits(intent, self._state_dict(), self.s.risk)
        if not ok:
            self._record("gate", "limit_rejected", symbol=cand.symbol, thesis_id=thesis_id,
                         reason=reason, detail={"notional": intent.notional},
                         level="warning", kind="risk")
            self.store.track_decision(cand.venue, cand.symbol, "rejected", f"limit: {reason}")
            summary["skipped"].append(f"{cand.symbol}:{reason}")
            return

        # GATE
        summary["state_path"].append(State.GATE.value)
        min_conf = self.s.risk.get("min_confidence", 0.55)
        # Read-only venues (e.g. Polymarket) can never auto-execute — any edge
        # there is surfaced for manual placement via the approval flow.
        executable = self._executable(cand.venue)
        auto = (executable
                and intent.notional <= self.s.auto_approve_max_notional
                and final_conf >= min_conf)
        if auto:
            self._record("gate", "auto_approved", symbol=cand.symbol, thesis_id=thesis_id,
                         reason=f"notional={intent.notional:.2f}<={self.s.auto_approve_max_notional} "
                                f"and conf={final_conf:.2f}>={min_conf}")
            self.store.track_decision(cand.venue, cand.symbol, "approved",
                                      f"auto-approved conf={final_conf:.2f} edge={sized.edge:.3f}")
        else:
            reason = (f"read-only venue {cand.venue}: manual execution"
                      if not executable else
                      f"needs operator OK: notional={intent.notional:.2f} "
                      f"(>{self.s.auto_approve_max_notional}) or conf={final_conf:.2f} (<{min_conf})")
            self.store.track_decision(cand.venue, cand.symbol,
                                      "manual" if not executable else "awaiting_approval", reason)
            if not self._human_gate(cand.symbol, thesis_id, intent.model_dump_json(),
                                    reason, summary):
                return

        # EXECUTE
        summary["state_path"].append(State.EXECUTE.value)
        self._execute(intent, summary)

    def process_approvals(self, summary) -> None:
        """Act on operator-approved entries, independent of the scan pipeline.

        For each approval the operator cleared, reconstruct the stored intent
        and execute it once (deterministic idempotency key per approval), then
        mark it 'consumed'. Single-market entries are executed here; arbitrage
        approvals (side='arbitrage') still flow through the scan path that has
        the live legs, so we leave those for _process_arbitrage.
        """
        for ap in self.store.approved_approvals():
            try:
                data = json.loads(ap["intent_json"])
            except Exception as e:  # noqa: BLE001
                self._record("gate", "approval_unparseable",
                             reason=f"approval {ap['id']} intent unreadable: {e}",
                             level="warning", kind="error")
                self.store.set_approval_status(ap["id"], "consumed")
                continue

            if data.get("side") == "arbitrage" or "venue" not in data:
                continue  # handled by the arbitrage scan path

            data["idempotency_key"] = f"approval-{ap['id']}"
            try:
                intent = Intent(**{k: v for k, v in data.items()
                                   if k in Intent.model_fields})
            except Exception as e:  # noqa: BLE001
                self._record("gate", "approval_invalid", symbol=data.get("symbol", ""),
                             reason=f"approval {ap['id']} not a valid intent: {e}",
                             level="warning", kind="error")
                self.store.set_approval_status(ap["id"], "consumed")
                continue

            self._record("gate", "human_approved", symbol=intent.symbol,
                         thesis_id=intent.thesis_id,
                         reason=f"operator approved (approval {ap['id']}); executing",
                         detail={"approval_id": ap["id"]})
            summary["state_path"].append(State.EXECUTE.value)
            self._execute(intent, summary)
            # One approval, one entry — consume it whether the fill succeeded,
            # was rejected, or was surfaced for manual placement, so we never
            # re-execute the same standing decision.
            self.store.set_approval_status(ap["id"], "consumed")

    def _human_gate(self, symbol, thesis_id, intent_json, request_reason, summary) -> bool:
        """Standing-decision approval gate shared by single-market and arbitrage
        trades. Returns True if cleared to execute now, False to skip this cycle.

        An operator decision written into the approvals table is honoured across
        cycles, so the loop neither spams new requests nor ignores an 'approve'.
        """
        existing = self.store.latest_approval_for(symbol)
        status = existing["status"] if existing else None
        if status == "approved":
            self.store.set_approval_status(existing["id"], "consumed")  # one approval, one entry
            self._record("gate", "human_approved", symbol=symbol, thesis_id=thesis_id,
                         reason=f"operator approved (approval {existing['id']}); executing",
                         detail={"approval_id": existing["id"]})
            return True
        if status == "pending":
            self._record("gate", "awaiting_approval", symbol=symbol, thesis_id=thesis_id,
                         reason=f"approval {existing['id']} still pending")
            summary["skipped"].append(f"{symbol}:awaiting-approval")
            return False
        if status in ("rejected", "consumed"):
            self._record("gate", f"skip_{status}", symbol=symbol, thesis_id=thesis_id,
                         reason=f"prior approval was {status}; not re-asking")
            summary["skipped"].append(f"{symbol}:{status}")
            return False
        approval_id = self.store.add_approval(intent_json)
        self._record("gate", "approval_requested", symbol=symbol, thesis_id=thesis_id,
                     reason=request_reason, detail={"approval_id": approval_id},
                     level="warning", kind="approval_request")
        summary["approvals"] += 1
        summary["skipped"].append(f"{symbol}:awaiting-approval")
        return False

    # ---------- market data ----------
    def _refresh_market_data(self) -> None:
        """Pull free live feeds (Kalshi + Polymarket) into the venue quote caches.
        Best-effort: a feed that's down or returns nothing leaves caches (and any
        seeded fixture quotes) untouched."""
        counts = {}
        for name, v in self.venues.items():
            if not hasattr(v, "refresh_quotes"):
                continue
            try:
                counts[name] = v.refresh_quotes()
            except Exception as e:  # noqa: BLE001
                self._record("market_data", "feed_error", symbol=name, reason=str(e),
                             level="warning", kind="error")
        if counts:
            self._record("market_data", "refreshed",
                         reason="; ".join(f"{k}={n}" for k, n in counts.items()),
                         detail=counts)

    def _enrich_one(self, cand) -> None:
        """Attach recent tweets to ONE candidate being (re)evaluated — cost-gated.

        twitterapi.io bills per post, so we: require TWITTER_ENABLED + a key,
        honour a persisted daily USD budget, cap calls per cycle, and record every
        read's cost to the store + decision trail."""
        if cand.kind == "arbitrage" or not (self.s.twitter_enabled and self.s.twitterapi_io_key):
            return
        if getattr(self, "_social_calls_this_cycle", 0) >= self.s.twitter_max_candidates:
            return
        if self.store.twitter_spend_today()["cost_usd"] >= self.s.twitter_daily_budget_usd:
            self._record("social", "budget_exhausted",
                         reason=f"twitter daily budget ${self.s.twitter_daily_budget_usd} reached")
            return
        query = self._twitter_query(cand)
        if not query:
            return
        client = twitter_ingest.get_client()
        before = client.cost_report()
        self._social_calls_this_cycle += 1
        try:
            tweets = client.search_tweets(query, max_results=self.s.twitter_max_results,
                                          since_hours=self.s.twitter_since_hours)
        except Exception as e:  # noqa: BLE001
            self._record("social", "feed_error", symbol=cand.symbol, reason=str(e),
                         level="warning", kind="error")
            return
        after = client.cost_report()
        reads = after["reads"] - before["reads"]
        cost = round(after["estimated_cost_usd"] - before["estimated_cost_usd"], 6)
        self.store.add_twitter_spend(reads, cost)
        cand.social = [f"@{t.author}: {t.text}" for t in tweets[:5]]
        self._record("social", "enriched", symbol=cand.symbol,
                     reason=f"{len(tweets)} tweets for {query!r} (+{reads} reads, +${cost:.4f})",
                     detail={"query": query, "reads": reads, "cost_usd": cost,
                             "sample": cand.social[:3]})

    def _twitter_query(self, cand) -> str:
        """Build a narrow query from the market's salient keywords.

        For directional crypto/stock candidates, lead with the ticker cashtag
        (e.g. $BTC) plus the asset name so we capture the real-time sentiment
        that drives short-term moves."""
        toks = [t for t in _tokens(cand.market) if not t.isdigit()]
        if getattr(cand, "kind", "event_contract") in ("crypto", "stock"):
            base = cand.symbol.split("/")[0].upper()
            return (f"${base} " + " ".join(toks[:3])).strip()
        return " ".join(toks[:5])

    # ---------- event change-detection ----------
    def _info_hash(self, cand) -> str:
        """Fingerprint of the qualitative info we have on a market (news only —
        cheap and fetched every cycle). A change here is a re-research trigger."""
        import hashlib
        blob = "|".join(sorted(cand.news))
        return hashlib.sha1(blob.encode("utf-8", "ignore")).hexdigest()[:16]

    def _should_research(self, cand, prior, info_hash) -> tuple[bool, str]:
        """Decide whether to (re)run the costly research pass on a tracked event.
        Re-research only on a *change* or staleness; otherwise just update memory."""
        if prior is None or prior.get("last_research_ts") is None:
            return True, "new event"
        # Relative move: a fixed absolute delta is meaningless across a $60k spot
        # price and a 0..1 contract, so we trigger on a percentage move instead.
        last = prior.get("last_price") or 0.0
        moved = abs(cand.price - last)
        moved_frac = (moved / last) if last else 1.0
        if moved_frac >= self.s.track_price_delta:
            return True, (f"price moved {last:.4f}->{cand.price:.4f} "
                          f"(Δ{moved_frac:.2%} ≥ {self.s.track_price_delta:.2%})")
        if info_hash != (prior.get("last_info_hash") or ""):
            return True, "new information (news changed)"
        try:
            import calendar
            # stored timestamps are UTC (store._now uses gmtime); compare in UTC.
            last_epoch = calendar.timegm(time.strptime(
                prior["last_research_ts"], "%Y-%m-%dT%H:%M:%S"))
            age_h = max(0.0, (time.time() - last_epoch) / 3600.0)
        except Exception:  # noqa: BLE001
            age_h = 1e9
        if age_h >= self.s.track_revalidate_hours:
            return True, f"stale ({age_h:.1f}h ≥ {self.s.track_revalidate_hours}h since last view)"
        return False, (f"unchanged (price {cand.price:.4f}, Δ{moved_frac:.2%}; "
                       f"last researched {age_h:.1f}h ago)")

    # ---------- cross-venue arbitrage ----------
    def _scan_arbitrage(self) -> list:
        """Surface cross-venue arbitrage candidates from configured/fixture pairs,
        priced off the venue adapters. A venue is executable here if it's enabled
        and not read-only (e.g. Polymarket is reference-only)."""
        cfg = self.s.arbitrage or {}
        pairs = list(cfg.get("pairs") or []) + fixture_arbitrage()
        # Optionally let the live feeds auto-discover equivalent markets across
        # venues by title overlap (heuristic — verify before trading for real).
        if cfg.get("auto_pair"):
            mbv = {name: getattr(v, "last_markets", [])
                   for name, v in self.venues.items() if getattr(v, "last_markets", None)}
            if len(mbv) >= 2:
                pairs = pairs + arb_ingest.propose_pairs(
                    mbv, min_overlap=cfg.get("min_title_overlap", 3))
        if not pairs:
            return []
        vcfg = self.s.venues.get("venues", {})
        exec_by_venue = {name: not vcfg.get(name, {}).get("read_only", False)
                         for name in self.venues}

        def quote_fn(venue, symbol):
            v = self.venues.get(venue)
            if v is None:
                return None
            try:
                return v.get_quote(symbol)
            except Exception:  # noqa: BLE001
                return None

        return arb_ingest.compute_arbitrage(
            pairs, quote_fn, exec_by_venue=exec_by_venue,
            min_divergence=cfg.get("min_divergence", 0.03))

    def _process_arbitrage(self, cand, summary) -> None:
        summary["state_path"].append(State.SIZE.value)
        fees_by_venue = {n: self.s.venues.get("venues", {}).get(n, {}).get("fees", {})
                         for n in self.venues}
        res = risk_engine.arbitrage(cand.legs, self._equity(), self.s.risk, fees_by_venue)
        thesis_id = self.store.add_thesis(cand.market, "arbitrage", 1.0, 1.0, "support")

        if res.qty <= 0:
            self._record("size", "arb_rejected", symbol=cand.symbol, thesis_id=thesis_id,
                         reason=res.reason, detail={"legs": [l.model_dump() for l in cand.legs]})
            summary["skipped"].append(f"{cand.symbol}:{res.reason}")
            return

        notional = res.qty * cand.price
        self._record("size", "arb_sized", symbol=cand.symbol, thesis_id=thesis_id,
                     reason=f"{int(res.qty)} pairs, divergence-edge ${res.edge:.2f}, "
                            f"fees ${res.est_cost:.2f}, full-lock={res.lock}",
                     detail={"qty": res.qty, "edge": res.edge, "fees": res.est_cost,
                             "lock": res.lock, "cost_per_pair": cand.price,
                             "legs": [l.model_dump() for l in cand.legs]})

        # GATE: only a fully-executable lock with small notional can auto-approve.
        # Anything with a manual (read-only-venue) leg always needs operator OK.
        summary["state_path"].append(State.GATE.value)
        auto = res.lock and notional <= self.s.auto_approve_max_notional
        if auto:
            self._record("gate", "auto_approved", symbol=cand.symbol, thesis_id=thesis_id,
                         reason=f"full lock, notional={notional:.2f}<={self.s.auto_approve_max_notional}")
        else:
            why = ("manual leg required (read-only venue)" if not res.lock
                   else f"notional {notional:.2f} > {self.s.auto_approve_max_notional}")
            intent_json = json.dumps({
                "symbol": cand.symbol, "side": "arbitrage", "qty": res.qty,
                "limit_price": cand.price, "notional": notional, "confidence": 1.0,
                "edge": res.edge, "legs": [l.model_dump() for l in cand.legs]},
                separators=(",", ":"))  # match latest_approval_for's spaceless LIKE
            if not self._human_gate(cand.symbol, thesis_id, intent_json,
                                    f"arbitrage needs operator OK: {why}", summary):
                return

        summary["state_path"].append(State.EXECUTE.value)
        self._execute_arb(cand, res, thesis_id, summary)

    def _execute_arb(self, cand, res, thesis_id, summary) -> None:
        """Execute the tradable legs; flag the rest for manual placement.

        We only auto-place buy/YES legs on funded venues — the paper model
        prices those honestly. NO legs (typically on read-only Polymarket) are
        surfaced as manual instructions so the operator completes the lock."""
        filled = 0
        for leg in cand.legs:
            if not leg.executable or leg.side not in ("yes", "buy"):
                self._record("execute", "manual_leg_required", symbol=leg.symbol,
                             thesis_id=thesis_id,
                             reason=f"place {leg.side} {int(res.qty)} @ {leg.price:.3f} "
                                    f"on {leg.venue} manually to complete the lock",
                             detail=leg.model_dump(), level="warning", kind="approval_request")
                continue
            adapter = self.venues.get(leg.venue)
            if adapter is None:
                self._record("execute", "no_adapter", symbol=leg.symbol, thesis_id=thesis_id,
                             reason=f"no adapter for {leg.venue}", level="warning", kind="error")
                continue
            idem = f"arb-{cand.symbol}-{leg.venue}-{thesis_id}"
            if self.store.trade_exists(idem):
                continue
            intent = Intent(venue=leg.venue, symbol=leg.symbol, side=leg.side,
                            qty=res.qty, limit_price=leg.price, kind="event_contract",
                            prob_estimate=1.0, confidence=1.0, edge=res.edge,
                            notional=res.qty * leg.price, thesis_id=thesis_id,
                            idempotency_key=idem)
            result = adapter.place_order(intent, idem)
            if result.status == "filled":
                self.store.record_trade(result, thesis_id)
                self.store.upsert_position(result.venue, result.symbol, result.side,
                                           result.qty, result.price)
                self._record("execute", "arb_leg_filled", symbol=leg.symbol, thesis_id=thesis_id,
                             reason=f"{leg.side} {result.qty} @ {result.price} on {leg.venue} "
                                    f"fee={result.fee}", kind="fill",
                             detail={"venue": leg.venue, "qty": result.qty,
                                     "price": result.price, "fee": result.fee, "idemp": idem})
                filled += 1
            else:
                self._record("execute", "arb_leg_rejected", symbol=leg.symbol, thesis_id=thesis_id,
                             reason=f"{result.status}: {result.reason}",
                             level="warning", kind="error")
        summary["trades"] += filled

    def _executable(self, venue: str) -> bool:
        """True if we can actually place orders on this venue (enabled + not
        read-only). Polymarket is read-only here, so it's analysis-only."""
        return not self.s.venues.get("venues", {}).get(venue, {}).get("read_only", False)

    def _execute(self, intent: Intent, summary) -> None:
        adapter = self.venues.get(intent.venue)
        if adapter is None:
            self._record("execute", "no_adapter", symbol=intent.symbol,
                         thesis_id=intent.thesis_id, reason=f"no adapter for venue {intent.venue}",
                         level="warning", kind="error")
            return
        if getattr(adapter, "is_live", False) and self.s.mode != "live":
            self._record("execute", "refused_live", symbol=intent.symbol,
                         thesis_id=intent.thesis_id,
                         reason="refusing live order: live preconditions unmet",
                         level="critical", kind="risk")
            return

        idem = intent.idempotency_key or uuid.uuid4().hex
        if self.store.trade_exists(idem):
            self._record("execute", "idempotent_skip", symbol=intent.symbol,
                         thesis_id=intent.thesis_id, reason=f"already filled (idemp={idem})")
            return

        # ExecutionAgent params (LLM optional)
        try:
            if self.llm.available() and self.llm.budget_remaining() > 0:
                params = self.execution_agent.run({"intent": intent})
            else:
                params = self.execution_agent.fallback(intent)
        except Exception:  # noqa: BLE001
            params = self.execution_agent.fallback(intent)
        intent.limit_price = params.limit_price
        self._record("execute", "order_params", symbol=intent.symbol, thesis_id=intent.thesis_id,
                     reason=f"{params.order_type} @ {params.limit_price} tif={params.time_in_force}",
                     detail={"order_type": params.order_type, "limit_price": params.limit_price,
                             "time_in_force": params.time_in_force, "post_only": params.post_only,
                             "qty": intent.qty})

        try:
            result = adapter.place_order(intent, idem)
        except Exception as e:  # noqa: BLE001
            # The venue can't auto-execute this order right now (e.g. a
            # read-only venue in live mode). Surface it for manual placement
            # instead of crashing the cycle. In paper mode read-only venues
            # simulate, so this path is only hit for genuine live gaps.
            self._record("execute", "manual_execution_required", symbol=intent.symbol,
                         thesis_id=intent.thesis_id,
                         reason=f"{intent.venue} cannot auto-execute ({e}); place "
                                f"{intent.side} {intent.qty} @ {intent.limit_price:.3f} manually",
                         detail={"venue": intent.venue, "qty": intent.qty,
                                 "limit_price": intent.limit_price},
                         level="warning", kind="approval_request")
            return
        if result.status == "filled":
            self.store.record_trade(result, intent.thesis_id)
            self.store.upsert_position(result.venue, result.symbol, result.side,
                                       result.qty, result.price)
            self._record("execute", "filled", symbol=result.symbol, thesis_id=intent.thesis_id,
                         reason=f"qty={result.qty} @ {result.price} fee={result.fee}",
                         detail={"qty": result.qty, "price": result.price, "fee": result.fee,
                                 "venue": result.venue, "idempotency_key": idem,
                                 "order_id": result.order_id}, kind="fill")
            summary["trades"] += 1
        else:
            self._record("execute", "order_rejected", symbol=result.symbol,
                         thesis_id=intent.thesis_id,
                         reason=f"{result.status}: {result.reason}",
                         level="warning", kind="error")

    def _snapshot(self) -> None:
        equity = self._equity()
        unrealized = sum(p.get("unrealized_pnl", 0.0) for p in self.store.open_positions())
        self.store.snapshot_pnl(equity, self.store.realized_pnl_today(),
                                unrealized, self.store.fees_today())

    def run_loop(self, max_iters: int | None = None, interval: float = 1800.0,
                 halt_poll: float = 60.0) -> None:
        i = 0
        while True:
            self.run_cycle()
            i += 1
            if max_iters is not None and i >= max_iters:
                break
            # When halted we used to exit, which made the process supervisor
            # (pm2) restart it in a tight loop. Instead stay alive and idle,
            # polling faster so an operator 'resume' is picked up promptly
            # (process_commands at the top of run_cycle clears the halt).
            time.sleep(min(interval, halt_poll) if self.halted else interval)
