# holdsay

Offline push-to-talk dictation for Windows. Moonshine tiny (fp32 ONNX) runs on your CPU. Nothing leaves the machine.

Run:

    uv sync
    uv run python -m holdsay

The first `uv sync` needs internet to fetch the Python libraries. After that, holdsay runs fully offline.

Hold the hotkey (Left Ctrl by default), speak, release. The text is pasted into the focused window; your clipboard is restored afterwards.
Ctrl+C in the console to quit.

Spoken commands at the end of a recording: "enter", "new line", "backspace", "delete line", "mark that" (flags the last dictation and saves its audio to log/flags/).

Hotkey, model, spoken commands and dev mode: edit settings.toml, then restart.

Log: every action goes to log/YYYY-MM-DD.jsonl. Replay one: `uv run python -m holdsay.replay log/<file>.jsonl`.

Model: Moonshine tiny by Useful Sensors (Moonshine AI), MIT license, from onnx-community/moonshine-tiny-ONNX. See models/moonshine-tiny-fp32/LICENSE.

Design rules: see CLAUDE.md (state + action -> new state).

License: MIT for the holdsay code (see LICENSE). The model has its own MIT notice (see models/moonshine-tiny-fp32/LICENSE).
