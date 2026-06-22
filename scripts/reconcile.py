#!/usr/bin/env python3
"""One-shot reconciliation report: internal positions vs venue-reported."""
import _bootstrap  # noqa: F401

from config.settings import load_settings
from src.data.store import Store
from src.agents.llm import LLMClient
from src.venues.factory import build_venues
from src.core.orchestrator import Orchestrator


def main():
    s = load_settings()
    store = Store(s.db_path)
    store.init_db()
    llm = LLMClient(s, store)
    venues = build_venues(s)
    orch = Orchestrator(s, store, llm, venues)

    internal = store.open_positions()
    print("Internal open positions:")
    for p in internal:
        print(f"  {p['venue']} {p['symbol']} qty={p['qty']} avg={p['avg_price']}")
    if not internal:
        print("  (none)")

    print("Venue-reported positions:")
    any_v = False
    for name, v in venues.items():
        for p in v.get_positions():
            any_v = True
            print(f"  {name} {p['symbol']} qty={p['qty']}")
    if not any_v:
        print("  (none)")

    ok = orch.reconcile()
    print(f"\nReconciliation: {'CLEAN' if ok else 'MISMATCH -> HALTED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
