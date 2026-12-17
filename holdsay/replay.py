"""Replay a log file through update. Prints each step. Runs no effects."""

import sys
from pathlib import Path

from holdsay.core import State, update
from holdsay.log import parse_action


def replay(path: Path) -> None:
    state = State("idle", "", False, ())
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        action = parse_action(line)
        state, effects = update(state, action)
        print(f"{number}. {action}")
        print(f"   state:   {state}")
        print(f"   effects: {effects}")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
