"""Windows SendInput and clipboard paste through ctypes only."""

import ctypes
import time
from ctypes import wintypes

INPUT_KEYBOARD: int = 1
KEYEVENTF_KEYUP: int = 0x0002

CF_UNICODETEXT: int = 13
GMEM_MOVEABLE: int = 0x0002
VK_V: int = 0x56
OPEN_TRIES: int = 10
OPEN_PAUSE_S: float = 0.01
PASTE_WAIT_S: float = 0.3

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


def press_vk(vk: int, times: int, modifiers: tuple[int, ...]) -> None:
    """Hold the modifiers, tap the key `times` times, release the modifiers."""
    items: list[INPUT] = [key_input(m, 0, 0) for m in modifiers]
    for _ in range(times):
        items.append(key_input(vk, 0, 0))
        items.append(key_input(vk, 0, KEYEVENTF_KEYUP))
    items.extend(key_input(m, 0, KEYEVENTF_KEYUP) for m in reversed(modifiers))
    send(items)


def load_user32() -> ctypes.WinDLL:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.OpenClipboard.argtypes = (wintypes.HWND,)
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.argtypes = ()
    user32.CloseClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = ()
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.IsClipboardFormatAvailable.argtypes = (wintypes.UINT,)
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = (wintypes.UINT,)
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = (wintypes.UINT, ctypes.c_void_p)
    user32.SetClipboardData.restype = ctypes.c_void_p
    return user32


def load_kernel32() -> ctypes.WinDLL:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalAlloc.argtypes = (wintypes.UINT, ctypes.c_size_t)
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalFree.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalFree.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    return kernel32


def open_clipboard(user32: ctypes.WinDLL) -> None:
    """Open the clipboard, retrying briefly while another app holds it."""
    for _ in range(OPEN_TRIES):
        if user32.OpenClipboard(None):
            return
        time.sleep(OPEN_PAUSE_S)
    raise SendInputError(f"OpenClipboard failed, error {ctypes.get_last_error()}")


def get_clipboard_text() -> str | None:
    """Return the clipboard text, or None if it holds no text."""
    user32 = load_user32()
    kernel32 = load_kernel32()
    open_clipboard(user32)
    try:
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise SendInputError(f"GlobalLock failed, error {ctypes.get_last_error()}")
        try:
            return ctypes.wstring_at(pointer)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def alloc_text(kernel32: ctypes.WinDLL, text: str) -> int:
    """Copy text as null-terminated UTF-16 into new moveable global memory."""
    data = text.encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        raise SendInputError(f"GlobalAlloc failed, error {ctypes.get_last_error()}")
    pointer = kernel32.GlobalLock(handle)
    if not pointer:
        kernel32.GlobalFree(handle)
        raise SendInputError(f"GlobalLock failed, error {ctypes.get_last_error()}")
    ctypes.memmove(pointer, data, len(data))
    kernel32.GlobalUnlock(handle)
    return handle


def set_clipboard_text(text: str | None) -> None:
    """Replace the clipboard with `text`, or just empty it when `text` is None."""
    user32 = load_user32()
    kernel32 = load_kernel32()
    open_clipboard(user32)
    try:
        user32.EmptyClipboard()
        if text is None:
            return
        handle = alloc_text(kernel32, text)
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            error = ctypes.get_last_error()
            kernel32.GlobalFree(handle)
            raise SendInputError(f"SetClipboardData failed, error {error}")
    finally:
        user32.CloseClipboard()


def paste_text(text: str) -> None:
    """Save the clipboard text, set ours, Ctrl+V, then restore the old text."""
    old = get_clipboard_text()
    set_clipboard_text(text)
    press_vk(VK_V, 1, (VK_CONTROL,))
    time.sleep(PASTE_WAIT_S)
    set_clipboard_text(old)
