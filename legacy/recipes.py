"""配方数据与选料策略。

放料原则：**能用低品质就用低品质**。
- 默认 base（普通）
- 只有 qualityText 明确要求「紫色/金色」的槽位才提升
- 同一槽位有多个候选食材时，优先背包里数量够、品质最低的
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "原始_catalog.json"

QUALITY_ORDER = {"base": 0, "purple": 1, "gold": 2}
QUALITY_LABEL = {"base": "普通", "purple": "紫色", "gold": "金色"}

# 类别 → 可放的具体食材（官方数据没有成员表，这里按手册素材整理，实测再校准）
CATEGORY_MEMBERS: dict[str, list[str]] = {
    "vegetable": ["cabbage", "potato", "tomato", "carrot", "eggplant", "chili",
                  "cucumber", "bamboo-shoot", "bamboo"],
    "red-vegetable": ["tomato", "chili", "carrot"],
    "green-vegetable": ["cabbage", "cucumber", "bamboo-shoot", "bamboo"],
    "yellow-vegetable": ["potato", "corn"],
    "fruit": ["apple", "plum", "mango", "pineapple", "blueberry", "strawberry",
              "avocado", "melon", "passion-fruit", "dragon-fruit", "cactus-fruit"],
    "red-fruit": ["apple", "strawberry", "dragon-fruit"],
    "green-fruit": ["avocado", "melon"],
    "blue-fruit": ["blueberry", "passion-fruit"],
    "yellow-fruit": ["mango", "pineapple", "plum"],
    "grain": ["wheat", "rice", "corn"],
    "seafood": ["shellfish", "shrimp", "crab", "lobster", "sea-urchin"],
    "meat": ["meat"],
    "animal-food": ["meat"],
    "egg": ["egg"],
    # 以下类别在手册数据里没有具体成员，运行时要靠背包试探
    "mushroom": [],
    "flower": [],
    "fish": [],
    "sea-fish": [],
    "freshwater-fish": [],
    "shellfish": [],
    "shrimp": [],
    "crab": [],
    "lobster": [],
    "plant-food": [],
    "sea-urchin": ["sea-urchin"],
}


def load_db() -> dict:
    cat = json.loads(DATA.read_text(encoding="utf-8"))["recipes"]
    return cat


def recipes(db: dict) -> list[dict]:
    return db["recipes"]


def find(db: dict, name: str):
    target = "".join((name or "").split())
    for r in recipes(db):
        if "".join(r["name"].split()) == target:
            return r
    return None


def quality_requirement(recipe: dict) -> dict[str, str]:
    """解析 qualityText，返回 {食材类别名: 最低品质}；未指定的槽位不在结果里。

    例：「小麦需紫色品质」→ {"小麦": "purple"}
        「1. 紫色 & 小麦」→ {"小麦": "purple"}
        「荤菜需紫色品质」→ {"荤菜": "purple"}
    """
    text = recipe.get("qualityText") or ""
    req = {}
    if not text:
        return req
    for quality, marks in (("gold", ("金",)), ("purple", ("紫",))):
        if not any(m in text for m in marks):
            continue
        hit = False
        for slot in recipe.get("slots") or []:
            for name in slot.get("ids") or []:
                if name and name in text:
                    req[name] = quality
                    hit = True
        if not hit:
            req["__all__"] = quality
    return req


def min_quality_for(slot: dict, recipe: dict) -> str:
    """该槽位至少要什么品质。"""
    req = quality_requirement(recipe)
    if "__all__" in req:
        return req["__all__"]
    for name in slot.get("ids") or []:
        if name in req:
            return req[name]
    return "base"


def candidate_ingredients(slot: dict, db: dict) -> list[str]:
    """槽位允许的食材：具体 ID 直接用；类别 ID 展开成成员表。"""
    kinds = {i["id"]: i.get("kind") for i in db.get("ingredients", [])}
    out: list[str] = []
    for iid in slot.get("ingredientIds") or []:
        if kinds.get(iid) == "category":
            out.extend(CATEGORY_MEMBERS.get(iid, []))
        else:
            out.append(iid)          # 具体食材（lobster / tomato ...）
    # 去重保序
    seen = set()
    return [i for i in out if not (i in seen or seen.add(i))]


def pick(slot: dict, recipe: dict, db: dict, inventory: dict | None = None,
         exclude: set[str] | None = None):
    """挑一个食材与品质（默认最低品质，够用就行）。

    inventory: {ingredient_id: {"base": n, "purple": n, "gold": n}}；None 表示不检查库存。
    exclude: 本道菜已经用过的食材（两个槽不能放同一种）。
    返回 (ingredient_id, quality) 或 (None, None)。
    """
    need = min_quality_for(slot, recipe)
    ids = candidate_ingredients(slot, db)
    if not ids:
        return None, None
    exclude = exclude or set()

    best = None
    for iid in ids:
        if iid in exclude:
            continue
        for quality in ("base", "purple", "gold"):
            if QUALITY_ORDER[quality] < QUALITY_ORDER[need]:
                continue                      # 达不到配方要求
            count = 1
            if inventory is not None:
                count = inventory.get(iid, {}).get(quality, 0)
                if count <= 0:
                    continue
            rank = (QUALITY_ORDER[quality], -count)
            if best is None or rank < best[0]:
                best = (rank, iid, quality)
    if best is None:
        return None, None
    return best[1], best[2]


def plan_recipe(recipe: dict, db: dict, inventory: dict | None = None) -> list[dict]:
    """给一道菜排好每个槽放什么：返回 [{slot, text, ingredient, quality, missing}]。"""
    used: set[str] = set()
    plan = []
    for slot in recipe.get("slots") or []:
        iid, quality = pick(slot, recipe, db, inventory, exclude=used)
        if iid is None:                      # 没有别的可选，允许同一种放两次
            iid, quality = pick(slot, recipe, db, inventory)
        if iid:
            used.add(iid)
        plan.append({
            "slot": slot.get("id"),
            "text": slot.get("rawText"),
            "relation": slot.get("relation"),
            "ingredient": iid,
            "quality": quality,
            "missing": iid is None,
        })
    return plan
