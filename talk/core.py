"""Pure state machine: update(state, action) -> (new_state, effects). No IO here."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

SAMPLE_RATE: int = 16000
MIN_SAMPLES: int = SAMPLE_RATE * 3 // 10  # 0.3 s

Samples = npt.NDArray[np.float32]


# State


@dataclass(frozen=True, slots=True)
class Idle:
    pass


@dataclass(frozen=True, slots=True)
class Recording:
    pass


@dataclass(frozen=True, slots=True)
class Transcribing:
    pass


State = Idle | Recording | Transcribing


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


@dataclass(frozen=True, slots=True, eq=False)
class Failed:
    message: str


Action = HotkeyDown | HotkeyUp | AudioCaptured | TextReady | Failed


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
class Log:
    message: str


Effect = StartMic | StopMic | Transcribe | TypeText | Log


def update(state: State, action: Action) -> tuple[State, list[Effect]]:
    match state, action:
        case Idle(), HotkeyDown():
            return Recording(), [StartMic()]
        case Recording(), HotkeyUp():
            return Transcribing(), [StopMic()]
        case Transcribing(), AudioCaptured(samples=samples):
            if len(samples) < MIN_SAMPLES:
                return Idle(), []
            return Transcribing(), [Transcribe(samples)]
        case Transcribing(), TextReady(text=text):
            if text.strip() == "":
                return Idle(), []
            return Idle(), [TypeText(text)]
        case _, Failed(message=message):
            return Idle(), [Log(message)]
        case _:
            return state, []
