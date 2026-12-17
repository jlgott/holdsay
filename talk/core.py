"""Pure state machine: update(state, action) -> (new_state, effects). No IO here."""

import string
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

SAMPLE_RATE: int = 16000
MIN_SAMPLES: int = SAMPLE_RATE * 3 // 10  # 0.3 s

Samples = npt.NDArray[np.float32]

Mode = Literal["idle", "recording", "transcribing"]
Key = Literal["enter", "shift_enter", "ctrl_backspace", "backspace"]
Which = Literal["current", "previous"]
Command = Literal["enter", "shift_enter", "ctrl_backspace", "delete_typed", "flag"]
COMMAND_PHRASES: tuple[str, ...] = (
    "enter",
    "new line",
    "backspace",
    "delete line",
    "flag that",
)


# State


@dataclass(frozen=True, slots=True)
class State:
    mode: Mode
    last_typed: str  # exact string talk last typed, leading space included


# Actions: things that happened


@dataclass(frozen=True, slots=True, eq=False)
class HotkeyDown:
    pass


@dataclass(frozen=True, slots=True, eq=False)
class HotkeyUp:
    pass


@dataclass(frozen=True, slots=True, eq=False)
class AudioCaptured:
    samples: Samples


@dataclass(frozen=True, slots=True, eq=False)
class TextReady:
    text: str
    transcribe_ms: int


@dataclass(frozen=True, slots=True, eq=False)
class Failed:
    message: str


@dataclass(frozen=True, slots=True, eq=False)
class FlagSaved:
    path: str


Action = HotkeyDown | HotkeyUp | AudioCaptured | TextReady | Failed | FlagSaved


# Effects: things to do


@dataclass(frozen=True, slots=True, eq=False)
class StartMic:
    pass


@dataclass(frozen=True, slots=True, eq=False)
class StopMic:
    pass


@dataclass(frozen=True, slots=True, eq=False)
class Transcribe:
    samples: Samples


@dataclass(frozen=True, slots=True, eq=False)
class TypeText:
    text: str


@dataclass(frozen=True, slots=True, eq=False)
class Press:
    key: Key
    times: int


@dataclass(frozen=True, slots=True, eq=False)
class SaveFlag:
    which: Which


@dataclass(frozen=True, slots=True, eq=False)
class Log:
    message: str


Effect = StartMic | StopMic | Transcribe | TypeText | Press | SaveFlag | Log


def clean_word(word: str) -> str:
    return word.lower().strip(string.punctuation)


def split_command(text: str) -> tuple[str, str]:
    """Return (text before the command, command phrase). Phrase is "" if none."""
    words = text.split()
    for size in (2, 1):
        if len(words) < size:
            continue
        phrase = " ".join(clean_word(word) for word in words[-size:])
        if phrase in COMMAND_PHRASES:
            before = " ".join(words[:-size]).removesuffix(",")
            return before, phrase
    return " ".join(words), ""


def command_effect(phrase: str, typed_length: int, alone: bool) -> Effect:
    match phrase:
        case "enter":
            return Press("enter", 1)
        case "new line":
            return Press("shift_enter", 1)
        case "backspace":
            return Press("ctrl_backspace", 1)
        case "delete line":
            return Press("backspace", typed_length)
        case "flag that":
            return SaveFlag("previous" if alone else "current")
        case _:
            return Log(f"unknown command: {phrase}")


def finish(state: State, text: str) -> tuple[State, list[Effect]]:
    """A transcript arrived: type the text, then run the command at its end."""
    before, phrase = split_command(text)
    effects: list[Effect] = []
    last_typed = state.last_typed
    if before != "":
        space = " " if state.last_typed != "" else ""
        last_typed = space + before
        effects.append(TypeText(last_typed))
    if phrase != "":
        effects.append(command_effect(phrase, len(last_typed), before == ""))
        if phrase != "flag that":
            last_typed = ""
    return State("idle", last_typed), effects


def update(state: State, action: Action) -> tuple[State, list[Effect]]:
    match state.mode, action:
        case "idle", HotkeyDown():
            return State("recording", state.last_typed), [StartMic()]
        case "recording", HotkeyUp():
            return State("transcribing", state.last_typed), [StopMic()]
        case "transcribing", AudioCaptured(samples=samples):
            if len(samples) < MIN_SAMPLES:
                return State("idle", state.last_typed), []
            return state, [Transcribe(samples)]
        case "transcribing", TextReady(text=text):
            if text.strip() == "":
                return State("idle", state.last_typed), []
            return finish(state, text)
        case _, FlagSaved():
            return state, []
        case _, Failed(message=message):
            return State("idle", state.last_typed), [Log(message)]
        case _:
            return state, []
