#!/usr/bin/env python3
"""Create the shared SQLite schema."""
import _bootstrap  # noqa: F401

from config.settings import load_settings
from src.data.store import Store, BRIDGE_TABLES


def main():
    s = load_settings()
    store = Store(s.db_path)
    store.init_db()
    print(f"Initialized DB at {s.db_path}")
    for t in BRIDGE_TABLES:
        cols = store.table_columns(t)
        print(f"  {t}: {', '.join(cols)}")


if __name__ == "__main__":
    main()
