"""把《星布谷地》窗口调成标准 16:9（默认 1920x1080），并报告改前/改后。

用法：
    runtime\\python\\python.exe tools\\set_window_169.py           # 改到 1920x1080
    runtime\\python\\python.exe tools\\set_window_169.py 1600 900  # 指定尺寸
    runtime\\python\\python.exe tools\\set_window_169.py --restore # 还原到上次记录的尺寸

只动窗口大小和位置，不接管输入、不点击。改前把原尺寸写进 calib/window_orig.json。
"""
from __future__ import annotations

import ctypes
import json
import sys
from ctypes import wintypes
from pathlib import Path

user32 = ctypes.WinDLL("user32")

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "calib"
ORIG = CALIB / "window_orig.json"

TITLE_KEYS = ("星布谷地", "Petit Planet", "Petit")

SWP_NOZORDER = 0x0004
SWP_SHOWWINDOW = 0x0040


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
        if cls.value in ("UnityWndClass", "UnrealWindow") and any(k in buf.value for k in TITLE_KEYS):
            hits.append(hwnd)
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    if not hits:
        raise SystemExit("找不到《星布谷地》窗口")
    return hits[0]


def get_rect(hwnd: int) -> tuple[int, int, int, int]:
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return (r.left, r.top, r.right - r.left, r.bottom - r.top)


def get_client(hwnd: int) -> tuple[int, int]:
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    return (r.right - r.left, r.bottom - r.top)


def main() -> int:
    CALIB.mkdir(parents=True, exist_ok=True)
    hwnd = find_window()
    x, y, w, h = get_rect(hwnd)
    cw, ch = get_client(hwnd)
    print(f"窗口句柄: {hwnd}")
    print(f"改前 外框: ({x},{y}) {w}x{h}   客户区: {cw}x{ch} 比例 {cw/ch:.4f}")

    restore = "--restore" in sys.argv
    if restore and ORIG.is_file():
        o = json.loads(ORIG.read_text(encoding="utf-8"))
        tw, th, tx, ty = o["w"], o["h"], o["x"], o["y"]
        print(f"还原到: ({tx},{ty}) {tw}x{th}")
    else:
        if not ORIG.is_file():
            ORIG.write_text(json.dumps({"x": x, "y": y, "w": w, "h": h}, indent=2), encoding="utf-8")
            print(f"已记录原尺寸 → {ORIG}")
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        tw = int(args[0]) if len(args) > 0 else 1920
        th = int(args[1]) if len(args) > 1 else 1080
        tx, ty = x, y
        print(f"目标: ({tx},{ty}) {tw}x{th}")

    user32.SetWindowPos(hwnd, 0, tx, ty, tw, th, SWP_NOZORDER | SWP_SHOWWINDOW)
    # 等 Unity 重绘
    import time
    time.sleep(1.2)

    x2, y2, w2, h2 = get_rect(hwnd)
    cw2, ch2 = get_client(hwnd)
    print(f"改后 外框: ({x2},{y2}) {w2}x{h2}   客户区: {cw2}x{ch2} 比例 {cw2/ch2:.4f}")
    if ch2:
        print(f"缩到短边720后: {int(cw2 * 720 / ch2)}x720  (代码假设 1280x720)")
    ok = abs(cw2 / ch2 - 16 / 9) < 0.01 if ch2 else False
    print("16:9?", "YES" if ok else "NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
