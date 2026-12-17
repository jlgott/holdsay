"""All IO: hotkey listener, mic, transcribe worker, typer. Edges post Actions to one queue."""

import queue
import threading
import time
import wave
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import sounddevice as sd
from pynput import keyboard

from holdsay.core import (
    MIN_SAMPLES,
    SAMPLE_RATE,
    Action,
    AudioCaptured,
    AudioSaved,
    Effect,
    Failed,
    FlagSaved,
    HotkeyDown,
    HotkeyUp,
    Key,
    Log,
    Press,
    SaveFlag,
    SaveRecording,
    StartMic,
    StopMic,
    TextReady,
    Transcribe,
    TypeText,
)
from holdsay.log import LOG_DIR
from holdsay.sendinput import (
    VK_BACK,
    VK_CONTROL,
    VK_RETURN,
    VK_SHIFT,
    SendInputError,
    paste_text,
    press_vk,
)
from holdsay.stt import Moonshine, transcribe


@dataclass(slots=True)
class Mic:
    chunks: list[npt.NDArray[np.float32]] = field(default_factory=list)
    stream: sd.InputStream | None = None
    previous_samples: npt.NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )
    last_samples: npt.NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )


@dataclass(slots=True)
class Held:
    down: bool = False


@dataclass(frozen=True, slots=True)
class Edges:
    actions: queue.Queue[Action]
    model: Moonshine
    mic: Mic


def on_press(
    actions: queue.Queue[Action],
    hotkey: keyboard.Key,
    held: Held,
    key: keyboard.Key | keyboard.KeyCode | None,
) -> None:
    """Windows repeats key-down while held: post HotkeyDown only the first time."""
    if key == hotkey and not held.down:
        held.down = True
        actions.put(HotkeyDown())


def on_release(
    actions: queue.Queue[Action],
    hotkey: keyboard.Key,
    held: Held,
    key: keyboard.Key | keyboard.KeyCode | None,
) -> None:
    if key == hotkey:
        held.down = False
        actions.put(HotkeyUp())


LLKHF_INJECTED = 0x10


class KeyData(Protocol):
    flags: int


def ignore_injected(msg: int, data: KeyData) -> bool:
    """pynput win32 filter: False hides our own SendInput keys from the callbacks."""
    return not data.flags & LLKHF_INJECTED


def start_hotkey_listener(
    actions: queue.Queue[Action], hotkey: keyboard.Key
) -> keyboard.Listener:
    held = Held()
    listener = keyboard.Listener(
        on_press=partial(on_press, actions, hotkey, held),
        on_release=partial(on_release, actions, hotkey, held),
        win32_event_filter=ignore_injected,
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
        samples = np.zeros(0, dtype=np.float32)
    else:
        samples = np.concatenate(mic.chunks)
    if len(samples) >= MIN_SAMPLES:
        mic.previous_samples = mic.last_samples
        mic.last_samples = samples
    return samples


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


def press_key(key: Key, times: int) -> None:
    match key:
        case "enter":
            press_vk(VK_RETURN, times, ())
        case "shift_enter":
            press_vk(VK_RETURN, times, (VK_SHIFT,))
        case "ctrl_backspace":
            press_vk(VK_BACK, times, (VK_CONTROL,))
        case "backspace":
            press_vk(VK_BACK, times, ())


def save_wav(samples: npt.NDArray[np.float32], folder: Path) -> str:
    """Write samples as 16 kHz mono 16-bit wav. Return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
    path = folder / f"{stamp}.wav"
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(pcm.tobytes())
    return str(path)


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
            try:
                paste_text(text)
            except SendInputError as error:
                edges.actions.put(Failed(f"typing failed: {error}"))
        case Press(key=key, times=times):
            try:
                press_key(key, times)
            except SendInputError as error:
                edges.actions.put(Failed(f"key press failed: {error}"))
        case SaveFlag(which=which):
            if which == "previous":
                samples = edges.mic.previous_samples
            else:
                samples = edges.mic.last_samples
            edges.actions.put(FlagSaved(save_wav(samples, LOG_DIR / "flags")))
        case SaveRecording():
            edges.actions.put(
                AudioSaved(save_wav(edges.mic.last_samples, LOG_DIR / "audio"))
            )
        case Log(message=message):
            print(message)
