#!/usr/bin/env python3
"""Report agent calibration (Brier score) from the journal."""
import json

import _bootstrap  # noqa: F401

from config.settings import load_settings
from src.data.store import Store
from src.journal.journal import calibration_report


def main():
    s = load_settings()
    store = Store(s.db_path)
    store.init_db()
    report = calibration_report(store)
    print(json.dumps(report, indent=2))
    if report["n"] == 0:
        print("No resolved theses yet — nothing to calibrate.")


if __name__ == "__main__":
    main()
