"""All IO: hotkey listener, mic, transcribe worker, typer. Edges post Actions to one queue."""

import queue
import threading
import time
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import numpy.typing as npt
import sounddevice as sd
from pynput import keyboard

from talk.core import (
    SAMPLE_RATE,
    Action,
    AudioCaptured,
    Effect,
    Failed,
    HotkeyDown,
    HotkeyUp,
    Key,
    Log,
    Press,
    StartMic,
    StopMic,
    TextReady,
    Transcribe,
    TypeText,
)
from talk.stt import Moonshine, transcribe

HOTKEY = keyboard.Key.ctrl_r


@dataclass(slots=True)
class Mic:
    chunks: list[npt.NDArray[np.float32]] = field(default_factory=list)
    stream: sd.InputStream | None = None


@dataclass(frozen=True, slots=True)
class Edges:
    actions: queue.Queue[Action]
    model: Moonshine
    mic: Mic
    typer: keyboard.Controller


def on_press(
    actions: queue.Queue[Action], key: keyboard.Key | keyboard.KeyCode | None
) -> None:
    if key == HOTKEY:
        actions.put(HotkeyDown())


def on_release(
    actions: queue.Queue[Action], key: keyboard.Key | keyboard.KeyCode | None
) -> None:
    if key == HOTKEY:
        actions.put(HotkeyUp())


def start_hotkey_listener(actions: queue.Queue[Action]) -> keyboard.Listener:
    listener = keyboard.Listener(
        on_press=partial(on_press, actions),
        on_release=partial(on_release, actions),
    )
    listener.start()
    return listener


def on_audio(
    chunks: list[npt.NDArray[np.float32]],
    indata: npt.NDArray[np.float32],
    frames: int,
    time_info: object,
    status: sd.CallbackFlags,
) -> None:
    chunks.append(indata[:, 0].copy())


def start_mic(mic: Mic) -> None:
    mic.chunks.clear()
    mic.stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=partial(on_audio, mic.chunks),
    )
    mic.stream.start()


def stop_mic(mic: Mic) -> npt.NDArray[np.float32]:
    if mic.stream is not None:
        mic.stream.stop()
        mic.stream.close()
        mic.stream = None
    if len(mic.chunks) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(mic.chunks)


def transcribe_job(
    actions: queue.Queue[Action],
    model: Moonshine,
    samples: npt.NDArray[np.float32],
) -> None:
    try:
        started = time.perf_counter()
        text = transcribe(model, samples)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        actions.put(TextReady(text, elapsed_ms))
    except Exception as error:  # noqa: BLE001 - a worker thread must report, never die
        actions.put(Failed(f"transcribe failed: {error}"))


def press_key(typer: keyboard.Controller, key: Key, times: int) -> None:
    for _ in range(times):
        match key:
            case "enter":
                typer.tap(keyboard.Key.enter)
            case "shift_enter":
                with typer.pressed(keyboard.Key.shift):
                    typer.tap(keyboard.Key.enter)
            case "ctrl_backspace":
                with typer.pressed(keyboard.Key.ctrl):
                    typer.tap(keyboard.Key.backspace)
            case "backspace":
                typer.tap(keyboard.Key.backspace)


def run_effect(effect: Effect, edges: Edges) -> None:
    match effect:
        case StartMic():
            try:
                start_mic(edges.mic)
            except sd.PortAudioError as error:
                edges.actions.put(Failed(f"mic failed: {error}"))
        case StopMic():
            edges.actions.put(AudioCaptured(stop_mic(edges.mic)))
        case Transcribe(samples=samples):
            worker = threading.Thread(
                target=transcribe_job,
                args=(edges.actions, edges.model, samples),
                daemon=True,
            )
            worker.start()
        case TypeText(text=text):
            edges.typer.type(text)
        case Press(key=key, times=times):
            press_key(edges.typer, key, times)
        case Log(message=message):
            print(message)
