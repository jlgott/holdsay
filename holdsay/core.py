"""Pure state machine: update(state, action) -> (new_state, effects). No IO here."""

import string
from dataclasses import dataclass, replace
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
Commands = tuple[tuple[str, Command], ...]  # (what you say, what it does)


# State


@dataclass(frozen=True, slots=True)
class State:
    mode: Mode
    last_typed: str  # exact string holdsay last typed, leading space included
    dev: bool
    commands: Commands


# Actions: things that happened


@dataclass(frozen=True, slots=True, eq=False)
class Started:
    model: str
    dev: bool
    commands: Commands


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


@dataclass(frozen=True, slots=True, eq=False)
class AudioSaved:
    path: str


Action = Started | HotkeyDown | HotkeyUp | AudioCaptured | TextReady | Failed | FlagSaved | AudioSaved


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
class SaveRecording:
    pass


@dataclass(frozen=True, slots=True, eq=False)
class Log:
    message: str


Effect = StartMic | StopMic | Transcribe | TypeText | Press | SaveFlag | SaveRecording | Log


def clean_word(word: str) -> str:
    return word.lower().strip(string.punctuation)


def to_command(name: str) -> Command | None:
    match name:
        case "enter" | "shift_enter" | "ctrl_backspace" | "delete_typed" | "flag":
            return name
        case _:
            return None


def split_command(text: str, commands: Commands) -> tuple[str, Command | None]:
    """Return (text before the command, command). Longest phrase wins."""
    words = text.split()
    longest = max((len(phrase.split()) for phrase, _ in commands), default=0)
    for size in range(min(longest, len(words)), 0, -1):
        spoken = " ".join(clean_word(word) for word in words[-size:])
        for phrase, command in commands:
            if phrase == spoken:
                before = " ".join(words[:-size]).removesuffix(",")
                return before, command
    return " ".join(words), None


def command_effect(command: Command, typed_length: int, alone: bool) -> Effect:
    match command:
        case "enter":
            return Press("enter", 1)
        case "shift_enter":
            return Press("shift_enter", 1)
        case "ctrl_backspace":
            return Press("ctrl_backspace", 1)
        case "delete_typed":
            return Press("backspace", typed_length)
        case "flag":
            return SaveFlag("previous" if alone else "current")


def finish(state: State, text: str) -> tuple[State, list[Effect]]:
    """A transcript arrived: type the text, then run the command at its end."""
    before, command = split_command(text, state.commands)
    effects: list[Effect] = []
    last_typed = state.last_typed
    if before != "":
        space = " " if state.last_typed != "" else ""
        last_typed = space + before
        effects.append(TypeText(last_typed))
    if command is not None:
        effects.append(command_effect(command, len(last_typed), before == ""))
        if command != "flag":
            last_typed = ""
    return replace(state, mode="idle", last_typed=last_typed), effects


def update(state: State, action: Action) -> tuple[State, list[Effect]]:
    match state.mode, action:
        case _, Started(dev=dev, commands=commands):
            return replace(state, dev=dev, commands=commands), []
        case "idle", HotkeyDown():
            return replace(state, mode="recording"), [StartMic()]
        case "recording", HotkeyUp():
            return replace(state, mode="transcribing"), [StopMic()]
        case "transcribing", AudioCaptured(samples=samples):
            if len(samples) < MIN_SAMPLES:
                return replace(state, mode="idle"), []
            if state.dev:
                return state, [Transcribe(samples), SaveRecording()]
            return state, [Transcribe(samples)]
        case "transcribing", TextReady(text=text):
            if text.strip() == "":
                return replace(state, mode="idle"), []
            return finish(state, text)
        case _, FlagSaved() | AudioSaved():
            return state, []
        case _, Failed(message=message):
            return replace(state, mode="idle"), [Log(message)]
        case _:
            return state, []
