"""生成「食材/类别 → 可匹配关键词」表。

数据来源：
  - data/原始_catalog.json 的 recipes.localizations.ingredients（50 条官方中文名）
  - creatures.data.creatures（317 条生物，kind = fish / shore / insect）
  - CATEGORY_MEMBERS（类别 → 具体食材 id，从 cooking_task 抄）

输出：data/ingredient_names.json
   { "<ingredientId>": {"name": "官方名", "match": ["可用于详情卡匹配的词", ...]}, ... }

为什么需要：探索模式下游戏只显示「? ???」，不给提示，只能拿配方数据去比对。
而配方写「谷物」、详情卡写「水稻 / 谷类作物」——字面对不上，必须展开成同义词才行。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "原始_catalog.json"
OUT = ROOT / "data" / "ingredient_names.json"

# 类别 → 具体食材 id（跟 cooking_task.CATEGORY_MEMBERS 保持一致）
CATEGORY_MEMBERS = {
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
    "seafood": ["shrimp", "crab", "lobster", "shellfish", "sea-urchin"],
    "meat": [],
    "animal-food": [],
    "egg": [],
}

# 手工补充：游戏详情卡副标题里出现、但数据里没有的词
# 来源：老大 2026-12-05 提供的两组实拍
#   水稻      → 「谷类作物」
#   胜利黎明蟹 → 「甲壳动物·蟹」
# 负向词：详情卡里出现这些，就不算命中（防止「菠萝」被「海菠萝」骗）
EXCLUDE = {
    "pineapple": ["海菠萝"],
}

EXTRA_ALIASES = {
    "grain": ["谷类作物", "谷物", "禾谷"],
    "seafood": ["甲壳动物", "软体动物", "棘皮动物", "被囊动物", "动物", "海鲜"],
    "fish": ["水生生物", "鱼"],
    "sea-fish": ["海鱼"],
    "freshwater-fish": ["河鱼", "淡水鱼"],
    "shrimp": ["虾"],
    "crab": ["蟹"],
    "lobster": ["龙虾"],
    "shellfish": ["贝", "蛤", "螺"],
    "sea-urchin": ["海胆", "棘皮"],
    "vegetable": ["蔬菜", "菜"],
    "fruit": ["水果"],
    "flower": ["鲜花", "花"],
    "milk": ["奶"],
    "meat": ["肉"],
    "egg": ["蛋"],
    "mushroom": ["蘑菇", "菌"],
    "animal-food": ["荤"],
    "plant-food": ["素"],
}


def strip_parens(text: str) -> str:
    """「水稻（稻米）」→「水稻」；「贝类（贝壳）」→「贝类」"""
    return re.sub(r"[（(][^）)]*[)）]", "", text or "").strip()


def main() -> int:
    cat = json.loads(DATA.read_text(encoding="utf-8"))
    names = cat["recipes"]["localizations"]["ingredients"]
    creatures = cat["creatures"]["data"]["creatures"]

    # 生物按 kind 分组，抽出名字（用作类别展开）
    by_kind: dict[str, list[str]] = {}
    for c in creatures:
        zh = (c.get("names") or {}).get("zh-CN")
        if zh:
            by_kind.setdefault(c.get("kind") or "", []).append(zh)

    out: dict[str, dict] = {}
    for iid, langs in names.items():
        zh = (langs or {}).get("zh-CN") or iid
        base = strip_parens(zh)
        match: list[str] = []

        def add(*words: str):
            for w in words:
                w = (w or "").strip()
                if w and w not in match:
                    match.append(w)

        add(base, zh)
        # 带「类」的名字也放一份去掉「类」的（虾类 → 虾）
        if base.endswith("类"):
            add(base[:-1])
        # 手工补充
        add(*EXTRA_ALIASES.get(iid, []))

        # 类别 → 展开成员的具体名
        for member in CATEGORY_MEMBERS.get(iid, []):
            mzh = (names.get(member) or {}).get("zh-CN")
            if mzh:
                mp = strip_parens(mzh)
                add(mp)
                # 「蟹类」还要放一个「蟹」—— 详情卡写的是「甲壳动物·蟹」，不带「类」字
                if mp.endswith("类"):
                    add(mp[:-1])

        # 生物类类别用 kind 展开（只放前若干个，太多没必要）
        if iid == "seafood":
            add(*by_kind.get("shore", [])[:0])      # 名字太多，靠关键词就够
        if iid in ("fish", "sea-fish", "freshwater-fish"):
            add(*by_kind.get("fish", [])[:0])

        # 负向词：某些食材名是别的名字的一部分（菠萝 ⊂ 海菠萝）
        exclude = EXCLUDE.get(iid, [])
        out[iid] = {"name": zh, "match": match}
        if exclude:
            out[iid]["exclude"] = exclude

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {OUT}  共 {len(out)} 条")
    print()
    for k in ("grain", "seafood", "fish", "sea-fish", "shrimp", "shellfish",
              "tomato", "milk", "meat", "mushroom", "egg", "fruit", "vegetable", "flower"):
        if k in out:
            print(f"  {k:16s} {out[k]['name']:8s} → {out[k]['match']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
