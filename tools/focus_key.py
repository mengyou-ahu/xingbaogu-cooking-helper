"""让《星布谷地》真正拿到键盘焦点，然后按一个键。

wincu 的 activate_window 报 activated 但 hasKeyboardFocus 一直是 false，
游戏收得到鼠标、收不到键盘。这里直接 SetForegroundWindow + 鼠标点一下画面，
再用带扫描码的 SendInput 发键（Unity 只认 RawInput / 扫描码）。

用法：
    runtime\\python\\python.exe tools\\focus_key.py f
    runtime\\python\\python.exe tools\\focus_key.py esc
    runtime\\python\\python.exe tools\\focus_key.py --click 800 400   # 只点一下
"""
from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cookpetit.input import click, press_name  # noqa: E402

user32 = ctypes.WinDLL("user32")
ROOT = Path(__file__).resolve().parents[1]
TITLE_KEYS = ("星布谷地", "Petit Planet", "Petit")


def find_window() -> int:
    hits: list[int] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, cls, 128)
        if cls.value == "UnityWndClass" and any(k in buf.value for k in TITLE_KEYS):
            hits.append(hwnd)
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    if not hits:
        raise SystemExit("找不到《星布谷地》窗口")
    return hits[0]


def force_focus(hwnd: int) -> None:
    """AttachThreadInput 是绕 SetForegroundWindow 限制最稳的办法。"""
    fg = user32.GetForegroundWindow()
    my_tid = ctypes.windll.kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    tgt_tid = user32.GetWindowThreadProcessId(hwnd, None)
    attached = []
    for tid in {fg_tid, tgt_tid}:
        if tid and tid != my_tid:
            if user32.AttachThreadInput(my_tid, tid, True):
                attached.append(tid)
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
    finally:
        for tid in attached:
            user32.AttachThreadInput(my_tid, tid, False)


def main() -> int:
    hwnd = find_window()
    force_focus(hwnd)
    time.sleep(0.5)
    fg = user32.GetForegroundWindow()
    print(f"hwnd={hwnd} foreground={fg} match={fg == hwnd}")

    args = sys.argv[1:]
    if not args:
        return 0
    if args[0] == "--click":
        x, y = int(args[1]), int(args[2])
        click(x, y)
        print(f"clicked ({x},{y})")
        return 0

    # 先点一下游戏画面上方（天空区，不碰 UI、不让角色走路），确保 Unity 拿到焦点
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    cx = r.left + (r.right - r.left) // 2
    cy = r.top + int((r.bottom - r.top) * 0.12)
    click(cx, cy)
    time.sleep(0.35)
    press_name(args[0])
    print(f"pressed {args[0]} (after focus click at {cx},{cy})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
