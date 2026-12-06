"""统一食材图标库：把 生物 / 作物 / 花卉 / 食材类别 合并，按烹饪类别索引。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TPL = ROOT / "templates"


def _imread(p: Path):
    """返回 (bgr, mask)；mask 来自 alpha，没有 alpha 时全 255。"""
    if not p.is_file():
        return None
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3], img[:, :, 3]
    return img, (np.ones(img.shape[:2], np.uint8) * 255)


def _load_manifest(name: str):
    p = TPL / name / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def build_index():
    """返回 {category: [(label, image)]}，category 是烹饪槽位用的类别 id。"""
    idx: dict[str, list] = {}

    def add(cat, label, pair):
        if pair is not None:
            idx.setdefault(cat, []).append((label, pair[0], pair[1]))

    # ---- 生物：鱼 / 海岸 ----
    for cid, info in _load_manifest("creatures").items():
        img = _imread(TPL / "creatures" / info["file"])
        kind, hab = info.get("kind"), info.get("habitat")
        label = f"{info.get('name') or cid}"
        if kind == "fish":
            if hab == "sea":
                add("sea-fish", label, img)
                add("fish", label, img)
            else:
                add("freshwater-fish", label, img)
                add("fish", label, img)
        elif kind == "shore":
            add("seafood", label, img)
            if hab == "intertidal":
                add("shellfish", label, img)

    # ---- 作物：按 ingredientId 归属 ----
    for key, info in _load_manifest("crops").items():
        img = _imread(TPL / "crops" / info["file"])
        ing = info.get("ingredient")
        name = info.get("name") or key
        if ing == "wheat":
            add("grain", name, img); add("wheat", name, img)
        elif ing == "rice":
            add("grain", name, img); add("rice", name, img)
        elif ing == "corn":
            add("grain", name, img); add("corn", name, img)
        elif ing in ("cabbage", "potato", "tomato", "carrot", "eggplant", "chili", "cucumber",
                     "bamboo-shoot", "bamboo", "pumpkin", "onion", "garlic"):
            add("vegetable", name, img); add(ing, name, img)
        elif ing in ("strawberry", "blueberry", "apple", "plum", "mango",
                     "pineapple", "melon", "avocado", "passion-fruit",
                     "dragon-fruit", "cactus-fruit"):
            add("fruit", name, img)
        elif ing:
            add("vegetable", name, img)

    # ---- 花卉 ----
    for key, info in _load_manifest("flowers").items():
        img = _imread(TPL / "flowers" / info["file"])
        add("flower", info.get("name") or key, img)

    # ---- 食材类别图标（含品质变体）----
    ing_man = _load_manifest("ingredients")
    for iid, vs in ing_man.items():
        for q in ("base", "purple", "gold"):
            if q not in vs:
                continue
            img = _imread(TPL / "ingredients" / q / vs[q]["file"])
            add(iid, f"{iid}({q})", img)
            # 类别组里的具体成员
            if iid in ("mushroom", "egg", "meat", "milk"):
                add("vegetable" if iid == "mushroom" else iid, f"{iid}({q})", img)

    return idx


def candidates_for_slot(slot: dict, idx: dict) -> list:
    """槽位要什么 → 候选图标列表。"""
    out = []
    ids = slot.get("ingredientIds") or []
    for iid in ids:
        out.extend(idx.get(iid, []))
    return out
