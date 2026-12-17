# holdsay — rules for every agent

Offline push-to-talk dictation for Windows. Hold a hotkey, speak, release: the words are typed into whatever window has focus (Claude Code terminal, browser text box). Nothing leaves the machine.

## The one architecture rule: state + action -> new state

The whole app is an Elm-style state machine (like Elm, or a React reducer):

```
update(state, action) -> (new_state, effects)
```

- `State` is plain, immutable, typed data (`@dataclass(frozen=True, slots=True)`).
- `Action` is a closed set of small typed dataclasses: things that happened ("key went down", "audio ready", "text ready", "error").
- `Effect` is a closed set of small typed dataclasses: things to do ("start mic", "stop mic", "transcribe this audio", "type this text").
- `update` is PURE. No IO, no clocks, no randomness, no globals. It only reads `state` + `action` and returns new data. Use `match` on the action/state types.
- All IO lives in **edges**: the hotkey listener, mic, model, and keyboard typer. Edges turn real-world events into `Action`s (posted to one queue) and carry out `Effect`s.
- `main` only wires: build edges, then loop `action = queue.get(); state, effects = update(state, action); run(effects)`.

Don't break this rule unless there is a written reason here why it cannot work.

## Write it to port to Rust

Python first, all bugs fixed in Python, then a straight port to Rust. So:

- Every function, argument, return and field is typed. `ruff` and `ty` must be clean.
- Unions of dataclasses stand in for Rust enums. `match` stands in for Rust `match`.
- No dicts as state, no inheritance, no nested functions or factories, no decorators beyond `dataclass`, no monkey-patching, no `Any`.
- Super simple, typed out in full. Readable beats clever. Short files, one job each.

## Other rules

- Fully offline. No network calls at runtime, no telemetry. Model files live in `models/` inside this folder.
- Hyper portable: copy the folder, `uv sync`, run. Python only via a `uv` venv in this folder, never system pip.
- Few dependencies. Ask before adding one.
- Insert text by pasting: save the clipboard text, set it, Ctrl+V, restore it.
- One change per commit.

## Layout

- `holdsay/core.py` — State, Action, Effect types and the pure `update`. No imports of IO libraries.
- `holdsay/stt.py` — Moonshine ONNX: `transcribe(audio) -> str`.
- `holdsay/edges.py` — hotkey listener, mic recorder, typer, effect runner.
- `holdsay/sendinput.py` — Windows `SendInput` via ctypes: `press_vk` (one `SendInput` call per batch) and `paste_text` (clipboard paste).
- `holdsay/settings.py` — load and validate `settings.toml`.
- `settings.toml` — hotkey, model, dev mode, spoken commands. The one place to change them.
- `holdsay/main.py` — wiring and the loop only.
- `models/moonshine-tiny-fp32/` — encoder/decoder fp32 ONNX + tokenizer. Any one precision variant per folder works; pick it in `settings.toml`.
