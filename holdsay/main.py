"""Wiring and the loop only."""

import queue
from pathlib import Path

from pynput import keyboard

from holdsay.core import Action, Started, State, update
from holdsay.edges import Edges, Mic, run_effect, start_hotkey_listener
from holdsay.log import LOG_DIR, append_action
from holdsay.settings import load_settings
from holdsay.stt import load_model

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    settings = load_settings(ROOT / "settings.toml")
    model = load_model(ROOT / "models" / settings.model)
    actions: queue.Queue[Action] = queue.Queue()
    edges = Edges(actions, model, Mic())
    start_hotkey_listener(actions, keyboard.Key[settings.hotkey])
    actions.put(Started(settings.model, settings.dev, settings.commands))
    state = State("idle", "", False, ())
    print(f"Ready. Hold {settings.hotkey} and speak. Ctrl+C to quit.")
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
