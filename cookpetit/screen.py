"""游戏窗口定位、截屏与尺寸基准换算。

所有识别与坐标都以 BASE_W×BASE_H（1280×720）为基准；
真实点击时再换算回客户区像素，这样换分辨率不用改任何常量。

2026-12-05 修正（三条都是实测踩出来的）：
1. 去掉 pywin32 依赖（runtime python 里没有），全部走 ctypes（win32g）；
2. PrintWindow 画的是整窗，含标题栏 —— 必须裁掉，否则内容区被纵向压缩，所有 y 偏；
3. 尺寸校验改成按 16:9 比例判断，不再要求精确等于 1280/1920/2560
   （实测客户区就是 1920×1081，差这一像素会把整条流程卡在门口）。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Optional

import numpy as np

from . import win32g

TITLE_KEYS = ("星布谷地", "Petit Planet", "Petit")
CLASS_NAMES = ("UnityWndClass", "UnrealWindow")

BASE_W, BASE_H = 1280, 720
MIN_REAL_W = 960          # 客户区最小宽度，低于此不干活
RATIO_TOLERANCE = 0.02    # 16:9 容差


class WindowError(RuntimeError):
    pass


def find_game_window() -> Optional[int]:
    hits: list[int] = []

    def cb(hwnd, _):
        if not win32g.IsWindowVisible(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(128)
        win32g.GetClassName(hwnd, cls, 128)
        title = ctypes.create_unicode_buffer(256)
        win32g.GetWindowText(hwnd, title, 256)
        if cls.value in CLASS_NAMES and any(k in title.value for k in TITLE_KEYS):
            hits.append(hwnd)
        return True

    win32g.EnumWindows(win32g.WNDENUMPROC(cb), 0)
    return hits[0] if hits else None


def client_box(hwnd: int) -> tuple[int, int, int, int]:
    """客户区在屏幕上的 (x, y, w, h)，物理像素。"""
    r = wintypes.RECT()
    win32g.GetClientRect(hwnd, ctypes.byref(r))
    w, h = r.right - r.left, r.bottom - r.top
    pt = wintypes.POINT(0, 0)
    win32g.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, w, h


def window_box(hwnd: int) -> tuple[int, int, int, int]:
    r = wintypes.RECT()
    win32g.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def client_offset(hwnd: int) -> tuple[int, int, int, int]:
    """客户区相对窗口外框的偏移 (ox, oy, cw, ch)。裁标题栏用。"""
    wx, wy, ww, wh = window_box(hwnd)
    cx, cy, cw, ch = client_box(hwnd)
    return cx - wx, cy - wy, cw, ch


def check_size(hwnd: int) -> tuple[int, int]:
    """校验客户区：按 16:9 比例判断（容忍 1 像素级别的差异）。"""
    w, h = client_box(hwnd)[2:]
    if h <= 0:
        raise WindowError("读不到客户区尺寸。")
    if w < MIN_REAL_W:
        raise WindowError(f"客户区只有 {w}×{h}，太小了，请把游戏窗口放大。")
    if abs(w / h - 16 / 9) > RATIO_TOLERANCE:
        raise WindowError(
            f"游戏客户区为 {w}×{h}（比例 {w / h:.4f}），不是 16:9。"
            "请把窗口调成 16:9（1280×720 或 1920×1080）。")
    return w, h


def grab(hwnd: int) -> np.ndarray:
    """截客户区并缩放到 1280×720 基准，返回 BGR。

    优先前台屏幕抓取；窗口被遮挡时回退 PrintWindow（会裁掉标题栏）。
    """
    import cv2

    if not win32g.IsWindow(hwnd):
        raise WindowError("游戏窗口已关闭。")
    frame = None
    if is_foreground(hwnd):
        frame = _grab_screen(hwnd)
    if frame is None:
        frame = _grab_printwindow(hwnd)
    if frame is None:
        frame = _grab_screen(hwnd)
    if frame is None:
        raise WindowError("截图失败。")
    h, w = frame.shape[:2]
    if (w, h) != (BASE_W, BASE_H):
        frame = cv2.resize(frame, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA)
    return frame.astype(np.uint8)


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


def _dib_to_array(mem, bmp, w: int, h: int):
    gdi32 = ctypes.WinDLL("gdi32")
    bi = BITMAPINFOHEADER()
    bi.biSize = ctypes.sizeof(bi)
    bi.biWidth = w
    bi.biHeight = -h
    bi.biPlanes = 1
    bi.biBitCount = 32
    buf = ctypes.create_string_buffer(w * h * 4)
    if not gdi32.GetDIBits(mem, bmp, 0, h, buf, ctypes.byref(bi), 0):
        return None
    return np.frombuffer(buf.raw, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()


def _grab_printwindow(hwnd: int):
    """截整窗再裁客户区 —— 不裁会把标题栏算进画面，纵向坐标全偏。"""
    gdi32 = ctypes.WinDLL("gdi32")
    ox, oy, cw, ch = client_offset(hwnd)
    wx, wy, ww, wh = window_box(hwnd)
    if ww <= 0 or wh <= 0:
        return None
    hdc = win32g.user32.GetDC(hwnd)
    if not hdc:
        return None
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, ww, wh)
    old = gdi32.SelectObject(mem, bmp)
    try:
        ok = win32g.user32.PrintWindow(hwnd, mem, 2)   # PW_RENDERFULLCONTENT
        arr = _dib_to_array(mem, bmp, ww, wh)
        if arr is None or not ok or int(arr.max()) == 0:
            return None
        cropped = arr[oy:oy + ch, ox:ox + cw]
        return cropped if cropped.size else None
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        win32g.user32.ReleaseDC(hwnd, hdc)


def _grab_screen(hwnd: int):
    """从屏幕直接 BitBlt 客户区（游戏必须在前台且未被遮挡）。"""
    gdi32 = ctypes.WinDLL("gdi32")
    x, y, w, h = client_box(hwnd)
    if w <= 0 or h <= 0:
        return None
    hdc = win32g.user32.GetDC(0)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mem, bmp)
    try:
        gdi32.BitBlt(mem, 0, 0, w, h, hdc, x, y, 0x00CC0020)   # SRCCOPY
        return _dib_to_array(mem, bmp, w, h)
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        win32g.user32.ReleaseDC(0, hdc)


def to_screen(hwnd: int, bx: int, by: int) -> tuple[int, int]:
    """1280×720 基准坐标 → 屏幕坐标。"""
    x, y, w, h = client_box(hwnd)
    return int(x + bx * w / BASE_W), int(y + by * h / BASE_H)


def to_base(hwnd: int, sx: int, sy: int) -> tuple[int, int]:
    """屏幕坐标 → 1280×720 基准坐标。"""
    x, y, w, h = client_box(hwnd)
    return int((sx - x) * BASE_W / w), int((sy - y) * BASE_H / h)


def is_foreground(hwnd: int) -> bool:
    return win32g.GetForegroundWindow() == hwnd


def bring_foreground(hwnd: int) -> None:
    """把游戏窗口激活到前台（处理 Windows 的前台锁定限制）。"""
    fg = win32g.GetForegroundWindow()
    if fg == hwnd:
        return
    tid_fg = win32g.GetWindowThreadProcessId(fg, None) if fg else 0
    tid_me = ctypes.windll.kernel32.GetCurrentThreadId()
    tid_hw = win32g.GetWindowThreadProcessId(hwnd, None)
    attached = []
    for tid in (tid_fg, tid_hw):
        if tid and tid != tid_me and tid not in attached:
            if win32g.AttachThreadInput(tid_me, tid, True):
                attached.append(tid)
    try:
        if win32g.IsIconic(hwnd):
            win32g.ShowWindow(hwnd, 9)
        win32g.SetForegroundWindow(hwnd)
        win32g.BringWindowToTop(hwnd)
    finally:
        for tid in attached:
            win32g.AttachThreadInput(tid_me, tid, False)
