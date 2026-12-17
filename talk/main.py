"""Wiring and the loop only."""

import queue
from pathlib import Path

from pynput import keyboard

from talk.core import Action, State, update
from talk.edges import Edges, Mic, run_effect, start_hotkey_listener
from talk.log import LOG_DIR, append_action
from talk.stt import load_model

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "moonshine-tiny"


def main() -> None:
    actions: queue.Queue[Action] = queue.Queue()
    edges = Edges(actions, load_model(MODEL_DIR), Mic(), keyboard.Controller())
    start_hotkey_listener(actions, keyboard.Key.ctrl_l)
    state = State("idle", "", False, ())
    print("Ready. Hold Right Ctrl and speak. Ctrl+C to quit.")
    while True:
        action = actions.get()
        append_action(LOG_DIR, action)
        new_state, effects = update(state, action)
        if new_state.mode != state.mode:
            print(new_state.mode)
        state = new_state
        for effect in effects:
            run_effect(effect, edges)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
