"""Action log: one JSON line per action, in log/YYYY-MM-DD.jsonl (UTC date)."""

import json
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from holdsay.core import (
    SAMPLE_RATE,
    Action,
    AudioCaptured,
    AudioSaved,
    Command,
    Failed,
    FlagSaved,
    HotkeyDown,
    HotkeyUp,
    Started,
    TextReady,
    to_command,
)

Logged = str | int | float | bool | list[list[str]]
LOG_DIR = Path(__file__).resolve().parent.parent / "log"


def action_fields(action: Action) -> dict[str, object]:
    """The logged fields of an action. Audio is logged as seconds, not samples."""
    match action:
        case AudioCaptured(samples=samples):
            return {"seconds": round(len(samples) / SAMPLE_RATE, 2)}
        case _:
            return {field.name: getattr(action, field.name) for field in fields(action)}


def action_line(action: Action, now: datetime) -> str:
    line: dict[str, object] = {
        "t": now.isoformat(),
        "action": type(action).__name__,
    }
    line.update(action_fields(action))
    return json.dumps(line)


def append_action(log_dir: Path, action: Action) -> None:
    now = datetime.now(UTC)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{now.date().isoformat()}.jsonl"
    with path.open("a", encoding="utf-8") as file:
        file.write(action_line(action, now) + "\n")


def parse_started(data: dict[str, Logged]) -> Started:
    pairs = data["commands"]
    if not isinstance(pairs, list):
        raise TypeError("Started in log has no commands list")
    commands: list[tuple[str, Command]] = []
    for phrase, name in pairs:
        command = to_command(name)
        if command is None:
            raise ValueError(f"unknown command in log: {name}")
        commands.append((phrase, command))
    return Started(str(data["model"]), bool(data["dev"]), tuple(commands))


def parse_action(line: str) -> Action:
    """Read one log line back into an action. Audio comes back as zeros."""
    data: dict[str, Logged] = json.loads(line)
    match data["action"]:
        case "Started":
            return parse_started(data)
        case "HotkeyDown":
            return HotkeyDown()
        case "HotkeyUp":
            return HotkeyUp()
        case "AudioCaptured":
            length = round(float(str(data["seconds"])) * SAMPLE_RATE)
            return AudioCaptured(np.zeros(length, dtype=np.float32))
        case "TextReady":
            return TextReady(str(data["text"]), int(str(data["transcribe_ms"])))
        case "Failed":
            return Failed(str(data["message"]))
        case "FlagSaved":
            return FlagSaved(str(data["path"]))
        case "AudioSaved":
            return AudioSaved(str(data["path"]))
        case name:
            raise ValueError(f"unknown action in log: {name}")
