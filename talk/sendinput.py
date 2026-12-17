"""Windows SendInput through ctypes only. One call per batch of keys."""

import ctypes
import time
from ctypes import wintypes

INPUT_KEYBOARD: int = 1
KEYEVENTF_KEYUP: int = 0x0002
KEYEVENTF_UNICODE: int = 0x0004

CHUNK_UNITS: int = 32
CHUNK_PAUSE_S: float = 0.01

VK_BACK: int = 0x08
VK_RETURN: int = 0x0D
VK_SHIFT: int = 0x10
VK_CONTROL: int = 0x11

ULONG_PTR = ctypes.c_size_t


class KEYBDINPUT(ctypes.Structure):
    _fields_ = (
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    )


class MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    )


class INPUT_UNION(ctypes.Union):
    _fields_ = (("ki", KEYBDINPUT), ("mi", MOUSEINPUT))


class INPUT(ctypes.Structure):
    _fields_ = (("type", wintypes.DWORD), ("u", INPUT_UNION))


class SendInputError(Exception):
    pass


def key_input(vk: int, scan: int, flags: int) -> INPUT:
    item = INPUT()
    item.type = INPUT_KEYBOARD
    item.u.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    return item


def send(items: list[INPUT]) -> None:
    """Send all inputs in one SendInput call. Raise if Windows took fewer."""
    count = len(items)
    if count == 0:
        return
    array = (INPUT * count)(*items)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT
    sent = user32.SendInput(count, array, ctypes.sizeof(INPUT))
    if sent != count:
        raise SendInputError(
            f"SendInput sent {sent} of {count}, error {ctypes.get_last_error()}"
        )


def chunk_units(units: list[int], size: int) -> list[list[int]]:
    """Split units into chunks of at most `size`, never ending on a high surrogate."""
    chunks: list[list[int]] = []
    start = 0
    while start < len(units):
        end = min(start + size, len(units))
        if end < len(units) and 0xD800 <= units[end - 1] <= 0xDBFF and end - start > 1:
            end -= 1
        chunks.append(units[start:end])
        start = end
    return chunks


def type_unicode(text: str) -> None:
    """Type text as unicode key events, one per UTF-16 code unit (pairs for emoji).

    Sent in small chunks with a short pause: some apps drop the tail of a big batch.
    """
    data = text.encode("utf-16-le")
    units = [int.from_bytes(data[i : i + 2], "little") for i in range(0, len(data), 2)]
    chunks = chunk_units(units, CHUNK_UNITS)
    for index, chunk in enumerate(chunks):
        if index > 0:
            time.sleep(CHUNK_PAUSE_S)
        items: list[INPUT] = []
        for unit in chunk:
            items.append(key_input(0, unit, KEYEVENTF_UNICODE))
            items.append(key_input(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
        send(items)


def press_vk(vk: int, times: int, modifiers: tuple[int, ...]) -> None:
    """Hold the modifiers, tap the key `times` times, release the modifiers."""
    items: list[INPUT] = [key_input(m, 0, 0) for m in modifiers]
    for _ in range(times):
        items.append(key_input(vk, 0, 0))
        items.append(key_input(vk, 0, KEYEVENTF_KEYUP))
    items.extend(key_input(m, 0, KEYEVENTF_KEYUP) for m in reversed(modifiers))
    send(items)
