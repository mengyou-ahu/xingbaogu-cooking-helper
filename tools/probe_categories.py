"""探针：自动进探索界面，然后逐个点左侧分类，每点一下存一张图。

用途：把「分类栏 7 个图标 = 哪些类别」一次探清楚。

用法：
    runtime\\python\\python.exe tools/probe_categories.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cookpetit import input as winput          # noqa: E402
from cookpetit import screen                   # noqa: E402

CALIB = ROOT / "calib"
TODO_TAG = ROOT / "templates" / "marks" / "todo_tag.png"

# 实测坐标（1280x720 基准）
CARD_DX, CARD_DY = 70, -3          # 卡片中心 = 角标左上 + (dx, dy)
EXPLORE_BTN = (1155, 665)          # 「探索菜肴」
CATEGORY_X = 52
CATEGORY_YS = [240, 302, 364, 427, 490, 553, 615]
BAG_FIRST = (135, 240)


def marks(frame, tpl, threshold=0.72):
    th, tw = tpl.shape[:2]
    hits = []
    for scale in (1.0, 0.9, 1.1, 0.8, 1.2):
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


def click_base(hwnd, bx, by, delay=0.6):
    screen.bring_foreground(hwnd)
    time.sleep(0.25)
    sx, sy = screen.to_screen(hwnd, bx, by)
    winput.click(sx, sy)
    time.sleep(delay)


def is_cook_list(frame) -> bool:
    """烹饪列表：左上角那条棕黄色页签 + 左侧浅蓝卡片墙。

    实测：列表 0.645 / 0.413，主场景 0.12 / 0.014，区分度足够。
    """
    hsv = cv2.cvtColor(frame[20:100, 20:430], cv2.COLOR_BGR2HSV)
    yellow = (cv2.inRange(hsv, np.array([8, 90, 120]), np.array([32, 255, 255])) > 0).mean()
    hsv2 = cv2.cvtColor(frame[110:600, 30:430], cv2.COLOR_BGR2HSV)
    blue = (cv2.inRange(hsv2, np.array([85, 40, 150]), np.array([110, 160, 255])) > 0).mean()
    return yellow > 0.40 or blue > 0.25


def find_todo(hwnd, tpl, tries: int = 8, log=print):
    """滚动找待掌握角标，返回 (frame, marks)。找不到就返回空。"""
    for i in range(tries):
        frame = screen.grab(hwnd)
        found = marks(frame, tpl)
        if found:
            log(f"  第 {i + 1} 屏找到 {len(found)} 个待掌握")
            return frame, found
        winput.wheel(*screen.to_screen(hwnd, 200, 320), -4)   # 必须落在左侧列表区，右侧 3D 场景滚不动
        time.sleep(0.75)
    return frame, []


def main() -> int:
    CALIB.mkdir(exist_ok=True)
    hwnd = screen.find_game_window()
    if hwnd is None:
        print("找不到游戏窗口")
        return 2
    for _ in range(20):
        try:
            w, h = screen.check_size(hwnd)
            print(f"客户区 {w}x{h} 比例 {w / h:.4f} OK")
            break
        except screen.WindowError as e:
            print("尺寸不对：", e)
            return 2

    tpl = cv2.imdecode(np.fromfile(str(TODO_TAG), np.uint8), cv2.IMREAD_COLOR)

    # 1. 不在列表才按 F 打开（在列表还按 F 会直接退出去）
    frame = screen.grab(hwnd)
    cv2.imencode(".png", frame)[1].tofile(str(CALIB / "p0_start.png"))
    if not is_cook_list(frame):
        print("→ 当前不在烹饪列表，按 F 打开")
        click_base(hwnd, 640, 90, 0.4)      # 点一下画面拿焦点
        winput.press_name("f")
        time.sleep(2.2)
        frame = screen.grab(hwnd)
    print("  当前是烹饪列表:", is_cook_list(frame))

    # 2. 滚动找待掌握卡片
    frame, found = find_todo(hwnd, tpl)
    if not found:
        print("× 找不到待掌握卡片，停")
        return 3

    tag = found[0]
    cx, cy = tag[0] + CARD_DX, tag[1] + CARD_DY
    print(f"→ 点开卡片 ({cx},{cy}) score={tag[4]:.3f}")
    click_base(hwnd, cx, cy, 1.0)
    cv2.imencode(".png", screen.grab(hwnd))[1].tofile(str(CALIB / "p1_popup.png"))

    # 3. 点「探索菜肴」
    print("→ 点探索菜肴")
    click_base(hwnd, *EXPLORE_BTN, 1.5)
    frame = screen.grab(hwnd)
    cv2.imencode(".png", frame)[1].tofile(str(CALIB / "p2_explore.png"))

    # 4. 逐分类点一遍
    for i, y in enumerate(CATEGORY_YS):
        click_base(hwnd, CATEGORY_X, y, 0.7)
        f = screen.grab(hwnd)
        cv2.imencode(".png", f)[1].tofile(str(CALIB / f"cat{i}_{y}.png"))
        # 取第一格那一小块，单独放大存，方便看是什么食材
        x0, y0 = BAG_FIRST
        cell = f[y0 - 32:y0 + 32, x0 - 32:x0 + 32]
        cell = cv2.resize(cell, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.imencode(".png", cell)[1].tofile(str(CALIB / f"cat{i}_{y}_cell.png"))
        print(f"  分类 {i}（y={y}）已存 cat{i}_{y}.png")

    print("完成，图在 calib/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
