"""Action log: one JSON line per action, in log/YYYY-MM-DD.jsonl (UTC date)."""

import json
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

from talk.core import SAMPLE_RATE, Action, AudioCaptured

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
