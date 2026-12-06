"""烹饪助手主程序（独立版，不依赖 MaaPetit）。

用法：
    python main.py scan              # 干跑：扫描待掌握卡片，点开读菜名，打印计划
    python main.py scan --limit 8    # 最多处理 8 张
    python main.py ocr               # 截一帧跑 OCR，看识别质量
    python main.py --debug           # 保存标注图到 logs/

前置：游戏 16:9 窗口，手动打开烹饪列表页，游戏在前台。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cookpetit import actions          # noqa: E402
from cookpetit import input as winput  # noqa: E402
from cookpetit import screen, vision   # noqa: E402

LOGS = ROOT / "logs"
DATA = ROOT / "data" / "原始_catalog.json"
TODO_TAG = ROOT / "templates" / "marks" / "todo_tag.png"

# 1280×720 基准布局（实测校准）
POPUP_ROI = (490, 140, 420, 200)      # 右侧浮层标题区
POPUP_NAME_HINT_Y = (185, 260)       # 菜名大概在这一带
BLANK_POINT = (960, 90)


def load_recipes() -> list[dict]:
    cat = json.loads(DATA.read_text(encoding="utf-8"))
    return cat["recipes"]["recipes"]


def norm(s: str) -> str:
    return "".join(ch for ch in (s or "") if ch.strip())


NON_DISH = ("等级", "详情", "力气", "熟练", "烹饪", "全部", "探索", "力气")


def match_name(recipes: list[dict], text: str):
    import difflib
    target = norm(text)
    if len(target) < 2 or any(k in target for k in NON_DISH):
        return None, 0.0
    best = (None, 0.0)
    for r in recipes:
        name = norm(r["name"])
        if not name:
            continue
        if name == target:
            return r, 1.0
        ratio = difflib.SequenceMatcher(None, name, target).ratio()
        if ratio > best[1]:
            best = (r, ratio)
    if best[1] >= 0.7:
        return best
    return None, 0.0


class Guard:
    """每一步动手前确认：窗口在、尺寸对、在前台。"""

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        screen.check_size(hwnd)

    def before_action(self) -> None:
        screen.check_size(self.hwnd)
        if not screen.is_foreground(self.hwnd):
            screen.bring_foreground(self.hwnd)
            time.sleep(0.35)
            if not screen.is_foreground(self.hwnd):
                raise screen.WindowError("游戏窗口不在前台，已暂停（请切回游戏后重跑）。")

    def click(self, bx: int, by: int, *, delay: float = 0.45) -> None:
        self.before_action()
        sx, sy = screen.to_screen(self.hwnd, bx, by)
        winput.click(sx, sy)
        time.sleep(delay)


def card_center_from_tag(tag) -> tuple[int, int]:
    x, y, w, h, _ = tag
    return int(x + w * 0.55), int(y - h * 1.25)


def wait_popup_name(guard, hwnd, ocr, recipes, timeout: float = 2.4):
    """点开卡片后轮询浮层，直到读到能匹配数据库的菜名。"""
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        shot = screen.grab(hwnd)
        hits = ocr.read(shot, POPUP_ROI, min_score=0.5)
        for h in hits:
            y = h["box"][1]
            if POPUP_NAME_HINT_Y[0] <= y <= POPUP_NAME_HINT_Y[1] and len(h["text"]) >= 2:
                last = h["text"]
                recipe, score = match_name(recipes, h["text"])
                if recipe:
                    return recipe, h["text"], score
        time.sleep(0.3)
    return None, last, 0.0


def cmd_scan(limit: int, debug: bool) -> int:
    hwnd = screen.find_game_window()
    if hwnd is None:
        print("找不到《星布谷地》窗口，请先打开游戏。")
        return 2
    guard = Guard(hwnd)
    recipe_tpls = vision.load_recipe_templates()
    tag_tpl = vision.imread_unicode(TODO_TAG)
    if tag_tpl is None:
        print("缺少 templates/marks/todo_tag.png")
        return 2
    ocr = vision.Ocr()
    recipes = load_recipes()

    LIST_CENTER = (250, 400)
    seen = set()
    plan = []
    processed = 0
    scrolls = 0
    empty_streak = 0
    prev_name = ""

    while processed < limit and scrolls < 12:
        frame = screen.grab(hwnd)
        tags = vision.find_marks(frame, tag_tpl, threshold=0.78)
        print(f"  第 {scrolls + 1} 屏：待掌握角标 {len(tags)} 个")
        empty_streak = empty_streak + 1 if not tags else 0
        if empty_streak >= 3:
            print("  连续 3 屏没有待掌握，停止。")
            break
        if not tags:
            guard.before_action()
            sx, sy = screen.to_screen(hwnd, *LIST_CENTER)
            winput.wheel(sx, sy, -3)
            scrolls += 1
            time.sleep(0.6)
            continue

        for tag in tags:
            if processed >= limit:
                break
            cx, cy = card_center_from_tag(tag)
            guard.click(cx, cy, delay=0.35)
            recipe, name, score = wait_popup_name(guard, hwnd, ocr, recipes)
            if name and name == prev_name:  # 浮层没切换，等一拍重读
                time.sleep(0.5)
                recipe, name, score = wait_popup_name(guard, hwnd, ocr, recipes)
            if recipe and recipe["id"] not in seen:
                seen.add(recipe["id"])
                plan.append(recipe)
                slots = " + ".join(s.get("rawText") or "" for s in recipe.get("slots") or [])
                print(f"[{processed + 1}] OK {recipe['name']}（OCR「{name}」{score:.2f}）· "
                      f"{recipe.get('utensilId')} · {slots} · Lv.{recipe.get('level')}")
                processed += 1
                prev_name = name
            else:
                print(f"[--] OCR「{name}」-> 未匹配")
            time.sleep(0.15)

        guard.before_action()
        sx, sy = screen.to_screen(hwnd, *LIST_CENTER)
        winput.wheel(sx, sy, -3)
        scrolls += 1
        time.sleep(0.6)

    if debug:
        LOGS.mkdir(exist_ok=True)
        out = LOGS / f"scan_{time.strftime('%H%M%S')}.png"
        cv2.imencode(".png", frame)[1].tofile(str(out))
        print("末帧:", out)

    print(f"\n计划：{len(plan)} 道 —— " + "；".join(r["name"] for r in plan))
    return 0


def cmd_ocr() -> int:
    hwnd = screen.find_game_window()
    if hwnd is None:
        print("找不到《星布谷地》窗口。")
        return 2
    screen.check_size(hwnd)
    frame = screen.grab(hwnd)
    ocr = vision.Ocr()
    hits = ocr.read(frame, None, min_score=0.45)
    print(f"OCR 命中 {len(hits)} 条：")
    for h in hits[:40]:
        print(f"  {h['score']:.2f}  {h['text']}")
    return 0


def cmd_cook(limit: int, debug: bool) -> int:
    """真实动作：探索 → 切厨具 → 放料 → 开始烹饪 → 等结果。"""
    hwnd = screen.find_game_window()
    if hwnd is None:
        print("找不到《星布谷地》窗口。")
        return 2
    guard = Guard(hwnd)
    db = load_recipes()
    db_full = {"recipes": db,
               "ingredients": json.loads(DATA.read_text(encoding="utf-8"))["recipes"]["ingredients"]}
    tag_tpl = vision.imread_unicode(TODO_TAG)
    ocr = vision.Ocr()
    if not ocr.init():
        print("OCR 初始化失败。")
        return 2
    seen = set()
    tried_tags = set()
    done = []
    scrolls = 0
    empty_streak = 0

    while len(done) < limit and scrolls < 10:
        frame = screen.grab(hwnd)
        tags = vision.find_marks(frame, tag_tpl, 0.78)
        empty_streak = empty_streak + 1 if not tags else 0
        if empty_streak >= 3:
            break
        if not tags:
            guard.before_action()
            winput.wheel(*screen.to_screen(hwnd, 250, 400), -3)
            scrolls += 1
            time.sleep(0.6)
            continue

        for tag in tags:
            if len(done) >= limit:
                break
            key = (tag[0] // 20, tag[1] // 20)
            if key in tried_tags:
                continue
            tried_tags.add(key)
            cx, cy = card_center_from_tag(tag)
            guard.click(cx, cy, delay=0.35)
            recipe, name, score = wait_popup_name(guard, hwnd, ocr, db)
            if not recipe or recipe["id"] in seen:
                print(f"[跳过] OCR「{name}」")
                continue
            seen.add(recipe["id"])
            print(""); print(f">> {recipe['name']}（OCR {score:.2f}）")

            # 1. 点「探索菜肴」
            frame = screen.grab(hwnd)
            box = actions.find_text_box(ocr, frame, "探索菜肴", (980, 590, 300, 130))
            if box is None:
                print("   找不到「探索菜肴」，跳过")
                continue
            actions.click_box(guard, box, 1.2)
            time.sleep(0.6)

            # 2. 切厨具
            utensil = recipe.get("utensilId")
            if utensil:
                ok = actions.set_utensil(guard, hwnd, ocr, utensil)
                print(f"   厨具 {utensil} → {'OK' if ok else '未确认'}")

            # 3. 放料
            slots_needed = len(recipe.get("slots") or [])
            actions.place_all(guard, hwnd, ocr, slots_needed,
                              debug_dir=str(LOGS) if debug else None)

            # 4. 开始烹饪
            if not actions.start_cooking(guard, hwnd, ocr):
                winput.press_name("esc")
                continue
            print("   烹饪中……")
            if actions.wait_success(hwnd, ocr):
                print("   ✅ 探索成功")
                done.append(recipe["name"])
            else:
                print("   ⚠ 未检测到「探索成功」")
            actions.dismiss_result(guard, hwnd, ocr)

    print(""); print(f"完成 {len(done)} 道：" + "；".join(done))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="星布谷地烹饪助手（独立版）")
    ap.add_argument("cmd", nargs="?", default="scan", choices=["scan", "cook", "ocr"])
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if args.cmd == "scan":
        return cmd_scan(args.limit, args.debug)
    if args.cmd == "cook":
        return cmd_cook(args.limit, args.debug)
    return cmd_ocr()


if __name__ == "__main__":
    raise SystemExit(main())
