"""SendInput 鼠标/键盘注入。

要点：键盘必须带扫描码（KEYEVENTF_SCANCODE），否则 Unity 只认 RawInput 会当没按过。
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010

ULONG_PTR = ctypes.POINTER(ctypes.c_ulong) if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _send(*inputs: INPUT) -> None:
    n = len(inputs)
    arr = (INPUT * n)(*inputs)
    sent = user32.SendInput(n, arr, ctypes.sizeof(INPUT))
    if sent != n:
        raise OSError(f"SendInput 失败：{ctypes.get_last_error()}")


def move_to(x: int, y: int) -> None:
    sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    nx = int(x * 65535 / max(1, sw - 1))
    ny = int(y * 65535 / max(1, sh - 1))
    _send(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=MOUSEINPUT(
        nx, ny, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, None))))


def click(x: int, y: int, *, delay: float = 0.05) -> None:
    move_to(x, y)
    time.sleep(0.02)
    _send(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=MOUSEINPUT(
        0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, None))))
    time.sleep(delay)
    _send(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=MOUSEINPUT(
        0, 0, 0, MOUSEEVENTF_LEFTUP, 0, None))))


MOUSEEVENTF_WHEEL = 0x0800


def wheel(x: int, y: int, notches: int) -> None:
    """在 (x,y) 滚动滚轮，notches>0 向上、<0 向下。"""
    move_to(x, y)
    time.sleep(0.02)
    delta = int(notches * 120)
    _send(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=MOUSEINPUT(
        0, 0, delta & 0xFFFFFFFF, MOUSEEVENTF_WHEEL, 0, None))))


def vk_to_scan(vk: int) -> int:
    return user32.MapVirtualKeyW(vk, 0)


def key_down(vk: int) -> None:
    scan = vk_to_scan(vk)
    _send(INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=KEYBDINPUT(
        0, scan, KEYEVENTF_SCANCODE, 0, None))))


def key_up(vk: int) -> None:
    scan = vk_to_scan(vk)
    _send(INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=KEYBDINPUT(
        0, scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, None))))


def press(vk: int, *, hold: float = 0.05) -> None:
    key_down(vk)
    time.sleep(hold)
    key_up(vk)


VK = {"esc": 0x1B, "enter": 0x0D, "f": 0x46, "tab": 0x09, "space": 0x20, "c": 0x43, "r": 0x52}


def press_name(name: str) -> None:
    vk = VK.get(name.lower())
    if vk is None:
        raise ValueError(f"未知按键：{name}")
    press(vk)
