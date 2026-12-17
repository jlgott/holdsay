"""Action log: one JSON line per action, in log/YYYY-MM-DD.jsonl (UTC date)."""

import json
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from talk.core import (
    SAMPLE_RATE,
    Action,
    AudioCaptured,
    Failed,
    FlagSaved,
    HotkeyDown,
    HotkeyUp,
    TextReady,
)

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


def parse_action(line: str) -> Action:
    """Read one log line back into an action. Audio comes back as zeros."""
    data: dict[str, str | int | float] = json.loads(line)
    match data["action"]:
        case "HotkeyDown":
            return HotkeyDown()
        case "HotkeyUp":
            return HotkeyUp()
        case "AudioCaptured":
            length = round(float(data["seconds"]) * SAMPLE_RATE)
            return AudioCaptured(np.zeros(length, dtype=np.float32))
        case "TextReady":
            return TextReady(str(data["text"]), int(data["transcribe_ms"]))
        case "Failed":
            return Failed(str(data["message"]))
        case "FlagSaved":
            return FlagSaved(str(data["path"]))
        case name:
            raise ValueError(f"unknown action in log: {name}")
