"""执行层：探索界面里切厨具、放料、开始烹饪。

坐标全部是 1280×720 基准，2026-12-05 在 1920×1081 客户区上实测校准。

实测布局（探索界面）：
    菜名            x 30~250,   y 10~85
    配方提示槽      (65,105) 和 (250,105)      ← 只显示「? ???」，点了没用
    左侧分类栏      x=52, y = 240/302/364/427/490/553/615，间距 62
                    实测：240=全部 302=水果 364=花卉 427=鱼 490=海鲜 553=蔬菜
    食材网格        起点 (135,240)，列距 75，行距 62，4 列
    右侧真槽位      (1208,325) 和 (1208,408)  ← 空槽是青绿问号，有料是亮色食材
    厨具按钮        (790,672)
    主按钮          (1075,672)  「食材不足」/「开始烹饪」
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from cookpetit import input as winput
from cookpetit import screen

ROOT = Path(__file__).resolve().parents[1]

# ── 实测坐标（1280×720 基准）──────────────────────────────
SLOT_CENTERS = [(1208, 325), (1208, 408)]
SLOT_R = 34
UTENSIL_BTN = (790, 672)
# 2026-12-06 重测：煮锅 766 / 烤箱 855 / 榨汁机 944（y=552）。
# 旧值 {"juicer": 870, "oven": 954} 把这两格名字写反了 —— 870 落在烤箱上，954 落在榨汁机上。
# 实际运行走 mp/cooking_task.py，那里已经改成按图标模板找格子；这份只做兜底，顺序别再写反。
UTENSIL_CELLS = {"pot": (766, 552), "oven": (855, 552), "juicer": (944, 552)}
ACTION_BTN = (1075, 672)
BAG_ORIGIN = (135, 240)
BAG_STEP = (75, 62)
BAG_COLS, BAG_ROWS = 4, 5
CATEGORY_X = 52
CATEGORY_YS = [240, 302, 364, 427, 490, 553, 615]
CATEGORY_ALL = 240
DISMISS_POINT = (1150, 560)     # 点这里关掉物品详情卡（槽位下方、场景上）

# 类别 → 具体食材图标 id（templates/ingredients/manifest.json 里的 key）
CATEGORY_MEMBERS = {
    "grain": ["wheat", "rice", "corn"],
    "vegetable": ["cabbage", "potato", "tomato", "carrot", "eggplant", "chili", "cucumber", "bamboo-shoot"],
    "red-vegetable": ["tomato", "chili", "carrot"],
    "green-vegetable": ["cabbage", "cucumber", "bamboo-shoot"],
    "yellow-vegetable": ["potato", "corn"],
    "fruit": ["apple", "plum", "mango", "pineapple", "blueberry", "strawberry", "avocado", "melon",
              "passion-fruit", "dragon-fruit", "cactus-fruit"],
    "red-fruit": ["apple", "strawberry", "dragon-fruit"],
    "green-fruit": ["avocado", "melon"],
    "blue-fruit": ["blueberry", "passion-fruit"],
    "yellow-fruit": ["mango", "pineapple", "plum"],
    "seafood": ["sea-urchin"],
    "meat": ["meat"],
    "animal-food": ["meat"],
    "egg": ["egg"],
    "milk": ["milk"],
    "garlic": ["garlic"],
}

ING_MANIFEST = ROOT / "templates" / "ingredients" / "manifest.json"
QUALITY_ORDER = ("base", "purple", "gold")


def _imread(path: Path):
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


def load_ing_icons() -> dict[str, list[np.ndarray]]:
    """{ingredient_id: [bgr, ...]}（各品质各一张，都当候选）"""
    if not ING_MANIFEST.is_file():
        return {}
    man = json.loads(ING_MANIFEST.read_text(encoding="utf-8"))
    out: dict[str, list[np.ndarray]] = {}
    for iid, versions in man.items():
        imgs = []
        for q in QUALITY_ORDER:
            if q in versions:
                img = _imread(ROOT / "templates" / "ingredients" / q / versions[q]["file"])
                if img is not None:
                    imgs.append(img[:, :, :3] if img.shape[2] == 4 else img)
        if imgs:
            out[iid] = imgs
    return out


# ── 槽位判定 ──────────────────────────────────────────────
def slot_empty(frame, i: int) -> bool:
    """空槽 = 青绿圆（HSV≈73,98,122）；有料 = 亮色（V 明显更高）。"""
    x, y = SLOT_CENTERS[i]
    patch = frame[y - SLOT_R:y + SLOT_R, x - SLOT_R:x + SLOT_R]
    if patch.size == 0:
        return True
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    teal = cv2.inRange(hsv, np.array([60, 55, 85]), np.array([95, 190, 165]))
    return float((teal > 0).mean()) > 0.35


def placed_count(frame, total: int = 2) -> int:
    return sum(1 for i in range(total) if not slot_empty(frame, i))


# ── 网格 ──────────────────────────────────────────────────
def bag_points():
    for r in range(BAG_ROWS):
        for c in range(BAG_COLS):
            yield BAG_ORIGIN[0] + c * BAG_STEP[0], BAG_ORIGIN[1] + r * BAG_STEP[1]


def cell_score(frame, point, templates: list[np.ndarray]) -> float:
    """在单格中心区域里比对一个食材图标，返回最佳分数。"""
    cx, cy = point
    half_w, half_h = 33, 27
    patch = frame[max(0, cy - half_h):cy + half_h, max(0, cx - half_w):cx + half_w]
    if patch.size == 0:
        return 0.0
    best = 0.0
    for tpl in templates:
        th, tw = tpl.shape[:2]
        for scale in (0.42, 0.5, 0.58, 0.66, 0.75):
            nw, nh = max(8, int(tw * scale)), max(8, int(th * scale))
            if nh > patch.shape[0] or nw > patch.shape[1]:
                continue
            tt = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(patch, tt, cv2.TM_CCOEFF_NORMED)
            _, sc, _, _ = cv2.minMaxLoc(res)
            if sc > best:
                best = float(sc)
    return best


def find_ingredient(frame, ids: list[str], icons: dict[str, list[np.ndarray]],
                    threshold: float = 0.55):
    """在网格里找指定食材，返回 (最佳点, id, 分数) 或 (None, None, 0)。"""
    pool = []
    for iid in ids:
        for img in icons.get(iid, []):
            pool.append((iid, img))
    if not pool:
        return None, None, 0.0
    best_pt, best_id, best_sc = None, None, 0.0
    for pt in bag_points():
        for iid, img in pool:
            sc = cell_score(frame, pt, [img])
            if sc > best_sc:
                best_pt, best_id, best_sc = pt, iid, sc
    if best_sc >= threshold:
        return best_pt, best_id, best_sc
    return None, None, best_sc


# ── 动作 ──────────────────────────────────────────────────
def click_box(guard, box, delay=0.5):
    x, y, w, h = box
    guard.click(x + w // 2, y + h // 2, delay=delay)


def set_category(guard, hwnd, y: int, delay: float = 0.6):
    guard.click(CATEGORY_X, y, delay=delay)


def dismiss_card(guard, delay: float = 0.3):
    """点掉物品详情卡（不关也能用，但会挡住网格，必须清）。"""
    guard.click(*DISMISS_POINT, delay=delay)


def set_utensil(guard, hwnd, utensil: str) -> bool:
    """点底部厨具按钮 → 点对应格子。返回是否点完（不做 OCR 复核）。"""
    guard.click(*UTENSIL_BTN, delay=0.6)
    guard.click(*UTENSIL_CELLS[utensil], delay=0.7)
    return True


def fill_slot(guard, hwnd, ids: list[str], icons, slot_i: int, debug_dir=None) -> bool:
    """往第 slot_i 个槽放一个属于 ids 类别的食材。成功返回 True。"""
    frame = screen.grab(hwnd)
    if not slot_empty(frame, slot_i):
        return True

    # 1. 先用类别筛选缩小范围（分类栏没有对应项就留在「全部」）
    cat_y = None
    for key in ids:
        if key == "grain":
            cat_y = None          # 分类栏没有「谷物」，留在全部里靠图标找
            break
        if key in ("seafood", "fish", "sea-fish", "shellfish"):
            cat_y = 490
            break
        if key in ("fruit", "red-fruit", "green-fruit", "blue-fruit", "yellow-fruit"):
            cat_y = 302
            break
        if key in ("vegetable", "red-vegetable", "green-vegetable", "yellow-vegetable"):
            cat_y = 553
            break
        if key in ("flower",):
            cat_y = 364
            break
    if cat_y:
        set_category(guard, hwnd, cat_y)

    # 2. 逐屏找图标
    for _screen_i in range(4):
        frame = screen.grab(hwnd)
        pt, iid, sc = find_ingredient(frame, ids, icons)
        if debug_dir:
            cv2.imencode(".png", frame)[1].tofile(f"{debug_dir}/fill_s{slot_i}_{_screen_i}.png")
        if pt is None:
            if debug_dir:
                print(f"      槽{slot_i + 1} 本屏没找到（最高分 {sc:.2f}），滚一屏")
            winput.wheel(*screen.to_screen(hwnd, 200, 400), -4)
            time.sleep(0.7)
            continue
        # 3. 点它，然后关掉详情卡，再看槽位
        guard.click(*pt, delay=0.55)
        if not slot_empty(screen.grab(hwnd), slot_i):
            print(f"      槽{slot_i + 1} ← {iid}（{sc:.2f}）@ ({pt[0]},{pt[1]})")
            return True
        print(f"      槽{slot_i + 1} 点了 {iid}（{sc:.2f}）但槽没变，跳过这格")
        dismiss_card(guard)
        # 把这一格排除：记下来跳过
        _excluded.add(pt)
        continue

    # 兜底：全部类别挨个试（游戏会拒绝不相容的，点了没变化就继续）
    print(f"      槽{slot_i + 1} 图标没匹配上，改用「全部」逐格试")
    set_category(guard, hwnd, CATEGORY_ALL)
    tried = 0
    for pt in bag_points():
        if pt in _excluded:
            continue
        if tried >= 12:
            break
        guard.click(*pt, delay=0.45)
        tried += 1
        if not slot_empty(screen.grab(hwnd), slot_i):
            print(f"      槽{slot_i + 1} ← 逐格试中 ({pt[0]},{pt[1]})")
            return True
        dismiss_card(guard)
    return False


_excluded: set[tuple[int, int]] = set()


def fill_all(guard, hwnd, recipe, icons, debug_dir=None) -> int:
    """按配方把两个槽都填上，返回填了几个。"""
    _excluded.clear()
    slots = recipe.get("slots") or []
    total = len(slots)
    for i, slot in enumerate(slots):
        ids = list(slot.get("ingredientIds") or [])
        if not fill_slot(guard, hwnd, ids, icons, i, debug_dir):
            print(f"      槽{i + 1}「{slot.get('rawText')}」放不进去")
            set_category(guard, hwnd, CATEGORY_ALL)
            return placed_count(screen.grab(hwnd), total)
    set_category(guard, hwnd, CATEGORY_ALL, delay=0.4)
    return placed_count(screen.grab(hwnd), total)


def start_cooking(guard, hwnd) -> bool:
    """点右下主按钮。按钮位置固定，不依赖 OCR。"""
    guard.click(*ACTION_BTN, delay=1.0)
    return True
