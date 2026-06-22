#!/usr/bin/env python3
"""Main entrypoint for the trading agent."""
import argparse

import _bootstrap  # noqa: F401

from config.settings import load_settings
from src.data.store import Store
from src.agents.llm import LLMClient
from src.venues.factory import build_venues
from src.core.orchestrator import Orchestrator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "live"], default=None)
    ap.add_argument("--once", action="store_true", help="run a single cycle")
    ap.add_argument("--loop", action="store_true", help="run continuously")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--interval", type=float, default=1800.0)
    args = ap.parse_args()

    import os
    if args.mode:
        os.environ["MODE"] = args.mode

    s = load_settings()
    store = Store(s.db_path)
    store.init_db()

    print("=== Trading agent starting ===")
    print(s.safe_summary())
    for w in s.warnings:
        store.emit_event("warning", "risk", w)

    llm = LLMClient(s, store)
    if not llm.available():
        store.emit_event("warning", "heartbeat",
                         "LLM unavailable (no OPENROUTER_API_KEY); research disabled")

    venues = build_venues(s)
    orch = Orchestrator(s, store, llm, venues)

    if args.loop:
        orch.run_loop(max_iters=args.max_iters, interval=args.interval)
    else:
        summary = orch.run_cycle()
        print("cycle summary:", summary)
    spend = store.llm_spend_today()
    print(f"LLM spend today: ${spend['cost_usd']:.5f} "
          f"(in={spend['tokens_in']} out={spend['tokens_out']})")


if __name__ == "__main__":
    main()
