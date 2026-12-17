# talk

Offline push-to-talk dictation for Windows. Moonshine tiny (ONNX) runs on your CPU. Nothing leaves the machine.

Run:

    uv sync
    uv run python -m talk.main

Hold the hotkey, speak, release. The text is typed into the focused window.
Ctrl+C in the console to quit.

Hotkey, model, spoken commands and dev mode: edit settings.toml, then restart.

Design rules: see CLAUDE.md (state + action -> new state).
