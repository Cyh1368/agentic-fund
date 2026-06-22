"""State enum + valid transitions for the PM loop."""
from __future__ import annotations

from enum import Enum


class State(str, Enum):
    IDLE = "IDLE"
    SCAN = "SCAN"
    RESEARCH = "RESEARCH"
    CRITIQUE = "CRITIQUE"
    SIZE = "SIZE"
    GATE = "GATE"
    EXECUTE = "EXECUTE"
    MONITOR = "MONITOR"
    JOURNAL = "JOURNAL"
    HALTED = "HALTED"


TRANSITIONS = {
    State.IDLE: {State.SCAN, State.HALTED},
    State.SCAN: {State.RESEARCH, State.MONITOR, State.IDLE, State.HALTED},
    State.RESEARCH: {State.CRITIQUE, State.SCAN, State.HALTED},
    State.CRITIQUE: {State.SIZE, State.SCAN, State.HALTED},
    State.SIZE: {State.GATE, State.SCAN, State.HALTED},
    State.GATE: {State.EXECUTE, State.SCAN, State.MONITOR, State.HALTED},
    State.EXECUTE: {State.MONITOR, State.JOURNAL, State.HALTED},
    State.MONITOR: {State.JOURNAL, State.IDLE, State.HALTED},
    State.JOURNAL: {State.IDLE, State.HALTED},
    State.HALTED: {State.IDLE},
}


def can_transition(a: State, b: State) -> bool:
    return b in TRANSITIONS.get(a, set())
