"""零依赖的「眼睛」：纯 ctypes 截游戏客户区，缩到 1280x720，可找「待掌握」角标。

不依赖 pywin32 / mss / Maa，runtime\\python 直接能跑。

用法：
    runtime\\python\\python.exe tools\\look.py save                 # 存一张 calib/look.png
    runtime\\python\\python.exe tools\\look.py marks                # 找待掌握角标并打印坐标
    runtime\\python\\python.exe tools\\look.py save --name foo.png
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

user32 = ctypes.WinDLL("user32")
gdi32 = ctypes.WinDLL("gdi32")

# 截图前先声明 DPI 感知，否则 125% 缩放下截错区域
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "calib"
TODO_TAG = ROOT / "templates" / "marks" / "todo_tag.png"
BASE_W, BASE_H = 1280, 720
TITLE_KEYS = ("星布谷地", "Petit Planet", "Petit")


def find_game_window() -> int | None:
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
    return hits[0] if hits else None


def client_box(hwnd: int) -> tuple[int, int, int, int]:
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    w, h = r.right - r.left, r.bottom - r.top
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, w, h


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def client_offset(hwnd: int) -> tuple[int, int, int, int]:
    """客户区相对窗口外框的偏移 (ox, oy, cw, ch)。

    PrintWindow 画的是整个窗口（含标题栏/边框），必须裁掉这部分，
    否则内容区被纵向压缩，所有 y 坐标都会偏。
    """
    wx, wy, ww, wh = window_rect(hwnd)
    cx, cy, cw, ch = client_box(hwnd)
    return cx - wx, cy - wy, cw, ch


def grab(hwnd: int):
    """PrintWindow 截整窗 → 裁客户区（BGR）。失败回退桌面 BitBlt。"""
    ox, oy, cw, ch = client_offset(hwnd)
    wx, wy, ww, wh = window_rect(hwnd)
    if ww <= 0 or wh <= 0:
        return None
    hdc = user32.GetDC(hwnd)
    if not hdc:
        return None
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, ww, wh)
    old = gdi32.SelectObject(mem, bmp)
    try:
        ok = user32.PrintWindow(hwnd, mem, 2)  # PW_RENDERFULLCONTENT
        bi = BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(bi)
        bi.biWidth = ww
        bi.biHeight = -wh
        bi.biPlanes = 1
        bi.biBitCount = 32
        buf = ctypes.create_string_buffer(ww * wh * 4)
        if not gdi32.GetDIBits(mem, bmp, 0, wh, buf, ctypes.byref(bi), 0):
            return None
        arr = np.frombuffer(buf.raw, dtype=np.uint8).reshape(wh, ww, 4)[:, :, :3].copy()
        if not ok or int(arr.max()) == 0:
            return _grab_screen(hwnd)
        cropped = arr[oy:oy + ch, ox:ox + cw]
        if cropped.size == 0:
            return _grab_screen(hwnd)
        return cropped
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(hwnd, hdc)


def _grab_screen(hwnd: int):
    x, y, w, h = client_box(hwnd)
    hdc = user32.GetDC(0)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mem, bmp)
    try:
        gdi32.BitBlt(mem, 0, 0, w, h, hdc, x, y, 0x00CC0020)  # SRCCOPY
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
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(0, hdc)


def norm_frame(hwnd: int):
    """截一帧并归一化到 1280x720 基准。"""
    raw = grab(hwnd)
    if raw is None:
        return None, None
    base = cv2.resize(raw, (BASE_W, BASE_H), interpolation=cv2.INTER_AREA)
    return base, raw


def find_marks(frame, tpl, threshold=0.72):
    th, tw = tpl.shape[:2]
    hits = []
    for scale in (1.0, 0.9, 1.1, 0.8, 1.2, 1.3):
        tt = cv2.resize(tpl, (max(8, int(tw * scale)), max(8, int(th * scale))),
                        interpolation=cv2.INTER_AREA)
        if tt.shape[0] > frame.shape[0] or tt.shape[1] > frame.shape[1]:
            continue
        res = cv2.matchTemplate(frame, tt, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= threshold)
        for y, x in zip(ys.tolist(), xs.tolist()):
            hits.append((int(x), int(y), tt.shape[1], tt.shape[0], float(res[y, x])))
    hits.sort(key=lambda h: h[4], reverse=True)
    kept = []
    for x, y, w, h, sc in hits:
        cx, cy = x + w / 2, y + h / 2
        if any(abs(cx - (kx + kw / 2)) < w * 0.7 and abs(cy - (ky + kh / 2)) < h * 0.7
               for kx, ky, kw, kh, _ in kept):
            continue
        kept.append((x, y, w, h, sc))
    return kept


def main() -> int:
    CALIB.mkdir(exist_ok=True)
    hwnd = find_game_window()
    if hwnd is None:
        print("找不到《星布谷地》窗口")
        return 2
    print(f"hwnd={hwnd} client={client_box(hwnd)}")
    base, raw = norm_frame(hwnd)
    if base is None:
        print("截图失败")
        return 2
    print(f"原图 {raw.shape[1]}x{raw.shape[0]} → 基准 {base.shape[1]}x{base.shape[0]}")

    args = sys.argv[1:] or ["save"]
    if args[0] == "save":
        name = "look.png"
        if "--name" in args:
            name = args[args.index("--name") + 1]
        out = CALIB / name
        cv2.imencode(".png", raw)[1].tofile(str(out))
        out2 = CALIB / (Path(name).stem + "_base.png")
        cv2.imencode(".png", base)[1].tofile(str(out2))
        print(f"已存 {out}\n     {out2}")
        return 0

    if args[0] == "marks":
        tpl = cv2.imdecode(np.fromfile(str(TODO_TAG), np.uint8), cv2.IMREAD_COLOR)
        if tpl is None:
            print("缺 todo_tag.png")
            return 2
        marks = find_marks(base, tpl)
        print(f"待掌握角标 {len(marks)} 个（1280x720 基准）：")
        for i, (x, y, w, h, sc) in enumerate(marks):
            print(f"  [{i}] 角标({x},{y},{w},{h}) score={sc:.3f}  → 卡片中心约 ({int(x + w * 0.55)},{int(y - h * 1.25)})")
        cv2.imencode(".png", base)[1].tofile(str(CALIB / "marks.png"))
        return 0

    print("未知命令")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
