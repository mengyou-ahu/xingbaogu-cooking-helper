"""烹饪解锁执行器（状态机版）。

学 MaaPetit 的判断思路：
- 每步先判断「现在在哪个界面」，再决定动作（不靠记状态，靠重新看）
- 一个界面用多个关键词共同判断，避免误判
- 动作后再看一次，确认真的变了
- 危险按钮（购买/退出/补签）进黑名单

界面关键词：
  scene         主场景（Esc / 背包 / F2）
  cook_list     烹饪列表（切换至自由烹饪 / 烹饪能力 / 简单）
  cook_popup    卡片浮层（详情 / 熟练度等级）
  cook_explore  探索界面（探索菜肴 / 全部 / 水果/水生生物 分类标题）
  cook_result   探索成功 / 获得物品
  item_card     物品详情卡（持有 / 获得途径）
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from ingredients_index import build_index, candidates_for_slot

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "原始_catalog.json"
TODO_TAG = ROOT / "templates" / "marks" / "todo_tag.png"

PAGE_KEYWORDS = {
    "cook_list": ("切换至自由烹饪", "烹饪能力", "简单", "招牌", "宴客"),
    "cook_popup": ("熟练度等级", "增加", "力气", "详情"),
    "cook_explore": ("探索菜肴", "全部"),
    "cook_result": ("探索成功", "获得物品", "点击屏幕继续", "第一次做出", "在禾夏"),
    "item_card": ("持有", "获得途径", "增加", "力气"),
    "scene": ("Esc", "背包", "F2", "F3", "活动中心"),
}
PAGE_MIN_HITS = {"cook_popup": 2, "cook_explore": 2, "item_card": 2, "scene": 2}

BTN_ROI = (980, 590, 300, 130)
UTENSIL_BTN = (790, 672)
# 厨具格子：**不再写死顺序**。点开 UTENSIL_BTN 后，工具出现在这条带子里。
# 2026-12-06 实测（1280×720 基准）：煮锅 766 / 烤箱 855 / 榨汁机 944，y=552。
# 旧表把 oven 和 juicer 写反了（juicer=870 其实落在烤箱格子上），
# 12-05 那批全是煮锅菜，所以一直没暴露；今天解锁烤箱，烤串类全点成榨汁机。
UTENSIL_PANEL = (700, 495, 1040, 610)
UTENSIL_CELLS = {"pot": (766, 552), "oven": (855, 552), "juicer": (944, 552)}
UTENSIL_TPL_DIR = ROOT / "templates" / "utensils"
_utensil_tpl = None


def _load_utensil_templates() -> dict:
    """templates/manifest.json 的 utensils 段 → {id: 图标}。"""
    global _utensil_tpl
    if _utensil_tpl is not None:
        return _utensil_tpl
    out = {}
    try:
        man = json.loads((ROOT / "templates" / "manifest.json").read_text(encoding="utf-8"))
        for uid, info in (man.get("utensils") or {}).items():
            p = UTENSIL_TPL_DIR / info["file"]
            if not p.is_file():
                continue
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]
            out[uid] = img
    except Exception as exc:                      # 模板缺失不该让整轮挂掉
        print(f"  [utensil] 读厨具模板失败：{exc}")
    _utensil_tpl = out
    return out


def locate_utensil(frame, utensil: str, min_score: float = 0.70):
    """在厨具面板带里按图标找目标工具，返回格子中心；找不到返回 None。

    为什么不再用固定坐标：解锁一个新工具，格子会重排/插入，写死的坐标就会点错旁边那个。
    阈值 0.70：面板打开时实测 pot 0.88 / oven 0.97 / juicer 0.98，
    面板关着时最高只有 0.55（灶台上的黄瓶子跟榨汁机长得很像），所以 0.70 留了足够的间隔。
    """
    tpl = _load_utensil_templates().get(utensil)
    if tpl is None or frame is None:
        return None
    x0, y0, x1, y1 = UTENSIL_PANEL
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    best_score, best_pt = 0.0, None
    for scale in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        tw = max(8, int(tpl.shape[1] * scale))
        th = max(8, int(tpl.shape[0] * scale))
        if tw >= roi.shape[1] or th >= roi.shape[0]:
            continue
        t = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
        _mn, mx, _mnl, mxl = cv2.minMaxLoc(res)
        if mx > best_score:
            best_score, best_pt = mx, (x0 + mxl[0] + tw // 2, y0 + mxl[1] + th // 2)
    if best_pt is None or best_score < min_score:
        return None
    return best_pt
BAG_ORIGIN = (136, 241)
BAG_STEP = (68, 72)
# 2026-12-07 用霍夫圆重新标定（1280×720 基准，背包 4×5 格）：
#   列心 136 / 205 / 272 / 340   行心 241 / 313 / …（步长 68 / 72）
# 旧值 (142,245) 步长 (75,63) 是 12-05 量的，游戏 UI 改过之后就对不上了。
# 后果很隐蔽：番茄土豆图标大、居中，偏 20 多像素照样认得出；
# 细长的辣椒被切掉半截，分类器一路认成生物。**网格先对准，再谈认不认得**。
BAG_COLS, BAG_ROWS = 4, 5
ALL_CATEGORY = (52, 240)
# 左侧分类栏 7 个图标（2026-12-05 实测，1280×720 基准，间距 62）：
#   240 全部 / 302 水果 / 364 花卉 / 427 鱼 / 490 海鲜 / 553 蔬菜 / 615 ?
CATEGORY_YS = [240, 302, 364, 427, 490, 553, 615]
CATEGORY_X = 52
CATEGORY_POS = {
    # 先按实测 y 填已知的，其余在运行时用 OCR 读标题自动补
    "fish": (52, 427), "freshwater-fish": (52, 427), "sea-fish": (52, 427),
    "seafood": (52, 490), "shellfish": (52, 490), "shrimp": (52, 490),
    "crab": (52, 490), "lobster": (52, 490), "sea-urchin": (52, 490),
    "vegetable": (52, 553), "red-vegetable": (52, 553),
    "green-vegetable": (52, 553), "yellow-vegetable": (52, 553),
}

# 配方 ingredientIds → 游戏分类栏标题（2026-12-05 用 OCR 探出来的真名）
# 游戏只有 6 个类别：水果类 / 鲜花 / 水生生物 / 海岸生物 / 谷物 / 蔬菜类
ID_TO_CATNAME = {
    "grain": "谷物", "wheat": "谷物", "rice": "谷物", "corn": "谷物",
    "fruit": "水果", "red-fruit": "水果", "green-fruit": "水果",
    "blue-fruit": "水果", "yellow-fruit": "水果",
    "apple": "水果", "plum": "水果", "mango": "水果", "pineapple": "水果",
    "blueberry": "水果", "strawberry": "水果", "avocado": "水果", "melon": "水果",
    "passion-fruit": "水果", "dragon-fruit": "水果", "cactus-fruit": "水果",
    "flower": "鲜花",
    "fish": "水生生物", "freshwater-fish": "水生生物", "sea-fish": "水生生物",
    "seafood": "海岸生物", "shellfish": "海岸生物", "shrimp": "海岸生物",
    "crab": "海岸生物", "lobster": "海岸生物", "sea-urchin": "海岸生物",
    "vegetable": "蔬菜", "red-vegetable": "蔬菜", "green-vegetable": "蔬菜",
    "yellow-vegetable": "蔬菜", "tomato": "蔬菜", "potato": "蔬菜", "chili": "蔬菜",
    "carrot": "蔬菜", "cabbage": "蔬菜", "cucumber": "蔬菜", "eggplant": "蔬菜",
    "garlic": "蔬菜", "bamboo-shoot": "蔬菜", "bamboo": "蔬菜",
}

# 真·具体食材（必须精确认）；其余当类别处理（同类任意一个都行）
CONCRETE_IDS = {
    "wheat", "rice", "corn", "apple", "plum", "mango", "pineapple", "blueberry",
    "strawberry", "avocado", "melon", "passion-fruit", "dragon-fruit", "cactus-fruit",
    "tomato", "potato", "chili", "carrot", "cabbage", "cucumber", "eggplant",
    "garlic", "bamboo-shoot", "bamboo", "sea-urchin",
}

# 宽类别：放同类任意一个都算对 —— 这类槽**绝不读详情卡**。
# 为什么：详情卡写的是「甲壳动物·虾」，而配方写「海鲜」，
# 字面对不上就会把有货的虾蟹全部跳过去（老大 2026-12-05 抓到的 bug）。
WIDE_CATEGORY_IDS = {
    "grain", "fruit", "flower", "fish", "seafood", "vegetable",
    "meat", "animal-food", "plant-food", "mushroom", "milk", "egg",
    "red-fruit", "green-fruit", "blue-fruit", "yellow-fruit",
    "red-vegetable", "green-vegetable", "yellow-vegetable",
}

# 品质优先级：基础 → 紫 → 金（老大 2026-12-05 定，2026-12-07 把紫金拆开）
QUALITY_RANK = {"base": 0, "purple": 1, "gold": 2}
DISMISS_POINT = (1150, 560)
PAUSE_FLAG = ROOT / "runtime" / "pause.flag"
# 停下来用的开关：建这个文件 → 程序跑完当前一步就退出。
# 2026-12-07 老大说"你启动的脚本我停不了"，就是缺这个 —— 之前只有暂停（pause.flag），
# 而且那份只有面板里按 F9 才建得出来，从终端拉起来的时候老大手上什么都没有。
STOP_FLAG = ROOT / "runtime" / "stop.flag"


class Stopped(Exception):
    """用户要求停止。"""


def check_stop():
    if STOP_FLAG.exists():
        raise Stopped()
# 品质策略（面板通过环境变量传进来）
#   strict  = 只用基础品质，没有就换菜，宁可做不出来也不烧紫色（默认）
#   relaxed = 没有基础品质时允许用紫色
# 紫、金分开两个开关（老大 2026-12-07 要的）：
#   关着 = 没要求时只拿基础品质的料，不烧高级的；
#   开着 = 缺基础的时候允许拿对应品质凑。
# 注意：**配方自己硬要求某品质时，开关管不着** —— 那种菜不用那个品质就做不出来，
# 148 个配方里 93 个带 qualityRules，硬拦着等于把大半菜单锁死。
ALLOW_PURPLE = os.environ.get("COOK_ALLOW_PURPLE", "0") == "1"
ALLOW_GOLD = os.environ.get("COOK_ALLOW_GOLD", "0") == "1"
if os.environ.get("COOK_QUALITY") == "relaxed":     # 兼容老面板
    ALLOW_PURPLE = True
QUALITY_POLICY = os.environ.get("COOK_QUALITY", "strict")   # 只留着打日志
     # 点这里关掉物品详情卡
LIST_CENTER = (200, 320)        # 滚轮必须落在左侧列表区，右侧 3D 场景滚不动
SAFE_POINT = (640, 640)

# ── 顶部菜品分类条（简单 / 招牌 / 宴客）────────────────────────────
# 2026-12-07 实测（1280×720 基准）：三个分类并排贴在顶部横幅里，
# **选中的那个会把自己撑宽**（图标 + 名字 + "已做/总数"），另外两个缩成 62px 的纯图标块。
# 于是"第 N 个分类"的绝对坐标会随当前选中项变化 —— 不能写死。
# 高亮块（浅黄底）左界实测：简单 58 / 招牌 110 / 宴客 166，右界 242 / 298 / 354。
# 只记左界就够反推"现在是第几个"，切换时按块边界相对挪一格。
TAB_BAR = (0, 20, 420, 60)              # x, y, w, h：只在这条带子里找高亮块
TAB_HL_LEFT = (58, 110, 166)            # 高亮块左界（第 1/2/3 个）
TAB_NAMES = ("简单", "招牌", "宴客")
TAB_SLOT_W = 52                         # 相邻两个高亮块左界之差，也是未选中槽位的宽度
TAB_HL_W = 184                          # 选中块自身宽度（图标+名字+数量），实测 58→242
TAB_LOCK_WORDS = ("解锁", "多多烹饪")     # 宴客要烹饪能力 8 级才开，没开时只有这句提示
LIST_SIG_ROI = (10, 90, 450, 570)       # 名单区，用来判"滚到底了没有"


def tab_highlight(frame):
    """顶部分类条里当前选中项的高亮块 → (左, 右)；认不出返回 None。

    横幅本身是深橙棕（V 通道偏低），选中的标签是浅黄（V 很高），
    用 HSV 的 V 区分，比认文字稳（名字后面还挂着"32/44"这种会变的东西）。
    """
    x, y, w, h = TAB_BAR
    h_, w_ = frame.shape[:2]
    patch = frame[y:min(y + h, h_), x:min(x + w, w_)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array((18, 40, 175), np.uint8), np.array((36, 175, 255), np.uint8))
    cols = m.sum(0) // 255
    xs = np.where(cols > patch.shape[0] * 0.25)[0]
    if len(xs) < 10:
        return None
    return int(xs.min()) + x, int(xs.max()) + x


def tab_index(frame):
    """当前选中的是第几个分类（1 简单 / 2 招牌 / 3 宴客）；认不出返回 0。"""
    hl = tab_highlight(frame)
    if not hl:
        return 0
    left = hl[0]
    best, best_d = 0, 999
    for i, ref in enumerate(TAB_HL_LEFT):
        d = abs(left - ref)
        if d < best_d:
            best, best_d = i + 1, d
    return best if best_d <= 26 else 0


def list_signature(frame):
    """名单区缩略图签名，用于判断"再滚一次还动不动"。"""
    x, y, w, h = LIST_SIG_ROI
    fh, fw = frame.shape[:2]
    patch = frame[y:min(y + h, fh), x:min(x + w, fw)]
    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 80), interpolation=cv2.INTER_AREA).astype(np.float32)


NON_DISH = ("等级", "详情", "力气", "熟练", "烹饪", "全部", "探索", "解锁",
            "能力", "风味", "主食", "素菜", "荤菜", "炒菜", "饮品", "增加")
DANGER = ("购买", "充值", "退出", "补签", "删除")
UTENSIL_LABEL = {"pot": "煮锅", "oven": "烤箱", "juicer": "榨汁机"}



ING_MANIFEST = ROOT / "templates" / "ingredients" / "manifest.json"
# 「食材 id / 类别 id → 可匹配关键词」，由 tools/build_ingredient_names.py 生成
ING_NAMES_FILE = ROOT / "data" / "ingredient_names.json"


def load_ing_names() -> dict:
    if not ING_NAMES_FILE.is_file():
        return {}
    try:
        return json.loads(ING_NAMES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


ING_NAMES = load_ing_names()


def load_creature_sets() -> dict:
    """配方里的「海鱼/虾类/海鲜…」→ 对应的生物 id 集合。

    这样分类器一旦认出 "creatures__41252"，就能判断它是不是海鱼。
    数据来源：catalog 的 creatures（kind + habitat + 名字）。
    """
    path = ROOT / "data" / "原始_catalog.json"
    if not path.is_file():
        return {}
    try:
        cat = json.loads(path.read_text(encoding="utf-8"))
        cs = cat["creatures"]["data"]["creatures"]
    except Exception:
        return {}

    fish = [c for c in cs if c.get("kind") == "fish"]
    shore = [c for c in cs if c.get("kind") == "shore"]

    def ids(items):
        return {str(c.get("id")) for c in items if c.get("id")}

    sea_fish = [c for c in fish if c.get("habitat") == "sea"]
    fresh = [c for c in fish if c.get("habitat") in
             ("river", "highlake", "lowlake", "waterfall")]

    def by_name(items, keys):
        return [c for c in items
                if any(k in ((c.get("names") or {}).get("zh-CN") or "") for k in keys)]

    sets = {
        "fish": ids(fish),
        "sea-fish": ids(sea_fish),
        "freshwater-fish": ids(fresh),
        "seafood": ids(shore),
        "shrimp": ids(by_name(shore, ("虾",))),
        "crab": ids(by_name(shore, ("蟹",))),
        "lobster": ids(by_name(shore, ("龙虾",))),
        "shellfish": ids(by_name(shore, ("蛤", "贝", "螺", "蛏", "鲍"))),
        "sea-urchin": ids(by_name(shore, ("海胆",))),
    }
    # 海鲜 = 全部海岸生物
    sets["seafood"] = ids(shore)
    return sets


CREATURE_SETS = load_creature_sets()
QUALITY_ORDER = ("base", "purple", "gold")


def slot_quality_need(recipe, slot_id: str) -> str:
    """这个槽**硬要求**什么品质？没要求返回 ""。

    配方里带 qualityRules，例如：
        [{"quality": "purple", "slotIds": ["s2"], "minCount": 1}]
    148 个配方里 93 个带这种要求（多数要紫，少数要金）。
    以前把紫金合并成一个大类，等于**看不出一槽要的是紫还是金**，
    这类菜就永远做不出来 —— 老大 2026-12-07 指出的就是这个。
    """
    for rule in (recipe.get("qualityRules") or []):
        if not isinstance(rule, dict):
            continue
        if slot_id in (rule.get("slotIds") or []):
            q = str(rule.get("quality") or "")
            if q in QUALITY_ORDER:
                return q
    return ""


def allowed_qualities(need: str) -> tuple:
    """这个槽能拿哪些品质的格子去放（从宽松到严格都在这）。"""
    if need == "gold":
        # 明确要金：紫的凑不了，别浪费
        return ("gold",)
    if need == "purple":
        # 明确要紫：紫的优先，金的开着也能用（高档往下兼容）
        return ("purple", "gold") if ALLOW_GOLD else ("purple",)
    out = ["base"]
    if ALLOW_PURPLE:
        out.append("purple")
    if ALLOW_GOLD:
        out.extend(("purple", "gold"))
    return tuple(dict.fromkeys(out))
CATEGORY_MEMBERS = {
    "vegetable": ["cabbage", "potato", "tomato", "carrot", "eggplant", "chili", "cucumber", "bamboo-shoot", "bamboo"],
    "red-vegetable": ["tomato", "chili", "carrot"],
    "green-vegetable": ["cabbage", "cucumber", "bamboo-shoot", "bamboo"],
    "yellow-vegetable": ["potato", "corn"],
    "fruit": ["apple", "plum", "mango", "pineapple", "blueberry", "strawberry", "avocado", "melon", "passion-fruit", "dragon-fruit", "cactus-fruit"],
    "red-fruit": ["apple", "strawberry", "dragon-fruit"],
    "green-fruit": ["avocado", "melon"],
    "blue-fruit": ["blueberry", "passion-fruit"],
    "yellow-fruit": ["mango", "pineapple", "plum"],
    "grain": ["wheat", "rice", "corn"],
    "seafood": ["shrimp", "crab", "lobster", "shellfish", "sea-urchin"],
    "meat": ["meat"], "animal-food": ["meat"], "egg": ["egg"],
    "fish": [], "sea-fish": [], "freshwater-fish": [],
    "mushroom": [], "flower": [], "plant-food": [],
}


def load_ing_icons():
    """{(ingredient_id, quality): image}"""
    if not ING_MANIFEST.is_file():
        return {}
    man = json.loads(ING_MANIFEST.read_text(encoding="utf-8"))
    out = {}
    for iid, vs in man.items():
        for q in QUALITY_ORDER:
            if q in vs:
                img = cv2.imdecode(np.fromfile(str(ROOT / "templates" / "ingredients" / q / vs[q]["file"]), np.uint8),
                                   cv2.IMREAD_COLOR)
                if img is not None:
                    out[(iid, q)] = img
    return out

def load_crop_aliases() -> dict:
    """`crops__<编号>` → 食材 id。

    训练集把同一食材的「基础 / 高级 / 特级」当成三个不同的类
    （一般番茄 crops__30220、巨型番茄 crops__30222、特级番茄 crops__30223），
    但配方里只写 `tomato`。不建这张表，模型认对了番茄也匹配不上 ——
    2026-12-07 老大号里躺着 10 个番茄、程序却报「整屏扫过没有」，
    就是卡在这里（模型给的是 crops__30222，`_match_class` 拿 "30222" 去比 "tomato"）。

    编号直接从官方素材文件名前缀取（30222_Item_207CropRes_juxingfanqie_s.png），
    不用手抄，素材更新了自动跟上。
    """
    try:
        man = json.loads((ROOT / "templates" / "ingredients" / "manifest.json")
                         .read_text(encoding="utf-8"))
    except Exception:
        return {}
    out = {}
    for ing, tiers in (man or {}).items():
        if not isinstance(tiers, dict):
            continue
        for info in tiers.values():
            fn = (info or {}).get("file") if isinstance(info, dict) else None
            if fn:
                out[f"crops__{fn.split('_')[0]}"] = ing
    return out


CROP_ALIASES = load_crop_aliases()


def _is_explore_header(frame) -> bool:
    """探索界面左上角那块青色标题条（实测青色占比 0.569 vs 其他界面 0.000）。"""
    if frame is None or frame.size == 0:
        return False
    roi = frame[0:90, 0:330]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    teal = cv2.inRange(hsv, np.array([80, 90, 120]), np.array([100, 255, 255]))
    return float((teal > 0).mean()) > 0.25


def load_recipes() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))["recipes"]


def _load_icons_alpha(base_only: bool = True) -> dict:
    """{ingredient_id: [(bgr, alpha)]} —— 保留 alpha 才能用遮罩匹配。

    base_only=True 时只加载**基础品质**模板：这样匹配上的格子就是基础品质的食材，
    紫的/金的匹配不上，天然就避开了。老大 2026-12-05 提醒过：
    别拿紫的高级货一直往里试。
    """
    if not ING_MANIFEST.is_file():
        return {}
    man = json.loads(ING_MANIFEST.read_text(encoding="utf-8"))
    qualities = ("base",) if base_only else QUALITY_ORDER
    out: dict = {}
    for iid, versions in man.items():
        imgs = []
        for q in qualities:
            if q not in versions:
                continue
            path = ROOT / "templates" / "ingredients" / q / versions[q]["file"]
            if not path.is_file():
                continue
            img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                imgs.append((img[:, :, :3], img[:, :, 3]))
            else:
                imgs.append((img[:, :, :3], np.full(img.shape[:2], 255, np.uint8)))
        if imgs:
            out[iid] = imgs
    return out


def match_recipe(db: dict, text: str):
    import difflib
    target = "".join((text or "").split())
    if len(target) < 2 or any(k in target for k in NON_DISH):
        return None, 0.0
    best = (None, 0.0)
    for r in db["recipes"]:
        name = "".join(r["name"].split())
        if name == target:
            return r, 1.0
        ratio = difflib.SequenceMatcher(None, name, target).ratio()
        if ratio > best[1]:
            best = (r, ratio)
    return best if best[1] >= 0.7 else (None, 0.0)


def find_marks(frame, tpl, threshold=0.75):
    th, tw = tpl.shape[:2]
    hits = []
    for scale in (1.0, 0.9, 1.1, 0.8, 1.2):
        tt = cv2.resize(tpl, (max(8, int(tw * scale)), max(8, int(th * scale))))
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



def red_area(frame, roi) -> float:
    """某个 ROI 里红色像素的面积（HSV 双区间，参照 MaaPetit 的 _has_red_dot）。"""
    rx, ry, rw, rh = roi
    patch = frame[ry:ry + rh, rx:rx + rw]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 145, 165], np.uint8), np.array([15, 255, 255], np.uint8))
    m2 = cv2.inRange(hsv, np.array([165, 145, 165], np.uint8), np.array([179, 255, 255], np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return float(max((cv2.contourArea(c) for c in cnts), default=0.0))



# 右侧槽位（空槽 = 青绿圆 + 问号；有料 = 亮色食材图）
# 实测：圆心 (1208,325) 和 (1208,408)，半径约 34，间距 83
EMPTY_LO = np.array([60, 55, 85], np.uint8)
EMPTY_HI = np.array([95, 190, 165], np.uint8)
SLOT_BASE = (1174, 291, 68, 68)
SLOT_STEP_Y = 83


def slot_roi(i: int):
    x, y, w, h = SLOT_BASE
    return (x, y + i * SLOT_STEP_Y, w, h)


def slot_changed(before, after, i: int, thresh: float = 2.5) -> bool:
    """点了一下之后，这个槽位里的画面变了没有 = 料到底进没进去。

    比任何颜色/角标判据都直接 —— 空槽是深色圆，放进食材就会变成别的东西。
    2026-12-07：紫色海鱼（一种只有一条）没有数量角标，光看角标会以为"没放进去"，
    于是 12 条候选全部试完还报"没找到可用食材"。
    """
    x, y, w, h = slot_roi(i)
    a = before[y:y + h, x:x + w]
    b = after[y:y + h, x:x + w]
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return False
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) > thresh


def is_empty_slot(frame, i: int) -> bool:
    """槽位里有没有料。

    2026-12-07 实测（1280×720，老大号的探索界面），空槽有两种长相：
      · 青色圆 + 问号      —— 还不知道该放什么
      · 深棕圆 + 类别图标  —— 已经知道要哪类了，但还没放
    两种的空槽**都不挂数量角标**，而有料一定在右上角挂一个橙色胶囊。
    所以判据看两样：
      1) 右上角橙色角标（最准）—— 番茄槽实测 0.18，三种空槽全是 0.00
      2) 兜底：中心够亮够艳（V>170 且 S>150），防止极少数不挂角标的情况
    以前判的是「有没有青色」，空槽一换长相就全线失准：槽明明空着，它说
    "已有材料，跳过"，于是反复报「食材不足」、同一道菜点到天荒地老。
    """
    x, y, w, h = slot_roi(i)
    cx, cy = x + w // 2, y + h // 2

    corner = frame[max(0, cy - 30):cy - 6, cx + 6:cx + 32]
    if corner.size:
        chsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(chsv, np.array([8, 150, 150], np.uint8),
                             np.array([28, 255, 255], np.uint8))
        if float((orange > 0).mean()) >= 0.08:
            return False

    core = frame[max(0, cy - 12):cy + 12, max(0, cx - 12):cx + 12]
    if core.size:
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 2].mean()) > 170 and float(hsv[:, :, 1].mean()) > 150:
            return False
    return True



def find_text_box(frame, ocr_hits, keyword: str):
    """全图里找含关键字的文字块，返回中心坐标；找不到返回 None。"""
    for h in ocr_hits:
        if keyword in h.text:
            x, y, w, hh = h.box
            return (x + w // 2, y + hh // 2)
    return None


def bag_points():
    for r in range(BAG_ROWS):
        for c in range(BAG_COLS):
            yield BAG_ORIGIN[0] + c * BAG_STEP[0], BAG_ORIGIN[1] + r * BAG_STEP[1]


class CookingRunner:
    # 2026-12-07：一旦会跨分类扫（简单44 + 招牌43），220 步根本不够走完，
    # 常常是"菜还没扫完就被步数掐掉"。放宽到 800，真正防死循环靠 idle 计数。
    MAX_STEPS = 800

    def __init__(self, rt, log=print):
        self.rt = rt
        self.log = log
        self.db = load_recipes()
        self.tpl = cv2.imdecode(np.fromfile(str(TODO_TAG), np.uint8), cv2.IMREAD_COLOR)
        self.done: list[str] = []
        self.failed: set[str] = set()
        self.attempted: set = set()
        self.current = None          # 当前正在处理的配方
        self.phase = "idle"          # idle / exploring
        self.max_recipes = 8
        self.tab = 1                 # 当前在哪个菜品分类（1 简单 / 2 招牌 / 3 宴客）
        self.last_sig = None         # 上一次滚动后的名单签名（判到底用）
        self.scroll_misses = 0       # 连续几次"滚了但画面没动"
        self.tabs_swept: set = set()  # 已经扫完的分类
        self.tab_fail = 0            # 当前分类里连续"做不了"的道数
        self.scroll_count = 0        # 这个分类里已经往下滚了几次
        self.pending_tab = 0         # 退出界面后要切到哪个分类（ESC 会退回主场景）
        # {(食材id...): 格子坐标} —— 同一个配方里已经放成功过的料，下次直接复用那个格子。
        # 2026-12-07 暖暖阳汤面：两个槽都要小麦，槽1 放完那格多出个红色「1」角标，
        # 图标被压花，槽2 再让模型认就认成生物了（0.43），于是"屏幕上有小麦却说没有"。
        self.cell_hint: dict = {}
        self.hwnd = None             # 非 None 时改用本机 SendInput 输入
        self.cats: dict = {}
        self.cls = None              # 图标分类器（有就用，没有就退回读详情卡）
        try:
            from cookpetit.icon_cls import IconClassifier
            onnx = ROOT / "data" / "train" / "icon_cls.onnx"
            classes = ROOT / "data" / "train" / "icon_classes.json"
            if onnx.is_file() and classes.is_file():
                self.cls = IconClassifier(onnx, classes)
                self.log(f"  [icon] 分类器已加载（{len(getattr(self.cls, 'classes', []))} 类）")
        except Exception as e:
            self.log(f"  [icon] 分类器没启用：{e}")

    # ── 输入层 ────────────────────────────────────────────
    def attach_input(self, hwnd: int) -> None:
        """接上自己的 SendInput 输入通道。

        为什么必须自己来：Maa 的 Seize 输入打不进这个 Unity 窗口 ——
        「探索菜肴」这种按钮反复点都没反应（日志里连续 13 次同一屏）。
        自己发 SendInput（带扫描码）就能进。
        """
        self.hwnd = hwnd

    # ── 看：界面判断 ──────────────────────────────────────
    def page(self, frame=None) -> str:
        frame = frame if frame is not None else self.grab()
        hits = self.rt.ocr(frame=frame)
        texts = [h.text for h in hits if getattr(h, "text", None)]

        # 探索界面：左上角那块青色标题条。
        # 实测青色占比 0.569（探索界面）vs 0.000（列表/浮层），比 OCR 关键词稳得多
        # ——之前按关键词判断，浮层里也有「探索菜肴」按钮，会误判成探索界面。
        if _is_explore_header(frame):
            return "cook_explore"

        best, best_score = "unknown", 0
        for name, keys in PAGE_KEYWORDS.items():
            score = sum(1 for k in keys if any(k in t for t in texts))
            if score > best_score:
                best, best_score = name, score
        need = PAGE_MIN_HITS.get(best, 1)
        return best if best_score >= need else "unknown"

    def grab(self):
        return self.rt.capture()

    def texts(self, frame=None):
        return [h.text for h in self.rt.ocr(frame=frame) if getattr(h, "text", None)]

    def find_button(self, frame):
        """全图找右下角按钮文字（自适应分辨率，不依赖固定 ROI）。"""
        hits = self.rt.ocr(frame=frame)
        best = None
        for hh in hits:
            t = hh.text
            if any(k in t for k in ("探索菜肴", "开始烹饪", "食材不足", "达到")):
                x, y, w, h = hh.box
                # 只认画面下半部分（按钮区），避免误认标题
                if y > 500:
                    if best is None or y > best[1][1]:
                        best = (t, hh.box)
        return (best[0], best[1]) if best else ("", None)

    def read_popup_name(self, frame, timeout=2.0):
        deadline = time.time() + timeout
        last = ""
        while time.time() < deadline:
            f = self.grab()
            for hh in self.rt.ocr(frame=f):
                if 150 <= hh.box[1] <= 300 and len(hh.text) >= 2 and not any(k in hh.text for k in NON_DISH):
                    last = hh.text
                    r, sc = match_recipe(self.db, hh.text)
                    if r:
                        return r, hh.text, sc
            time.sleep(0.3)
        return None, last, 0.0

    def read_level(self) -> str:
        for t in self.texts():
            if t.startswith("Lv") or "烹饪能力" in t:
                return t
        return ""

    # ── 手 ────────────────────────────────────────────────
    def wait_if_paused(self) -> None:
        """面板按 F9 / 点暂停时，这里会一直等着，期间完全不碰鼠标键盘。

        runtime/stop.flag 出现了就整个停下（老大随时能掐）。
        """
        check_stop()
        while PAUSE_FLAG.exists():
            time.sleep(0.15)
            check_stop()

    def click(self, x, y, delay=0.6):
        self.wait_if_paused()
        if self.hwnd:
            from cookpetit import input as _wi
            from cookpetit import screen as _ws
            # SendInput 会被拒绝（错误码 5 = 拒绝访问）当游戏不在前台、
            # 或者有别的高权限窗口抢焦点时。以前这里直接抛异常，
            # 整个任务当场崩掉，日志里只剩一段 traceback。
            # 现在：拉回前台重试几次，还不行就记一条日志跳过这一次点击。
            last = None
            for attempt in range(3):
                try:
                    _ws.bring_foreground(self.hwnd)
                    time.sleep(0.15 if attempt else 0)
                    _wi.click(*_ws.to_screen(self.hwnd, x, y))
                    time.sleep(delay)
                    return
                except OSError as e:
                    last = e
                    time.sleep(0.35)
            self.log(f"  [input] 这次点击被系统拒了（{last}），跳过 ({x},{y})")
            time.sleep(delay)
            return
        self.rt.click(x, y, post_delay=delay)

    def scroll(self, notches: int):
        """notches 正数 = 看下面的内容：手指从下往上拖，页面往下走。"""
        if self.hwnd:
            from cookpetit import input as _wi
            from cookpetit import screen as _ws
            from cookpetit import screen as _ws
            last = None
            for attempt in range(3):
                try:
                    _ws.bring_foreground(self.hwnd)
                    _wi.wheel(*_ws.to_screen(self.hwnd, LIST_CENTER[0], LIST_CENTER[1]), -notches)
                    time.sleep(0.75)
                    return
                except OSError as e:
                    last = e
                    time.sleep(0.3)
            self.log(f"  [input] 滚轮被系统拒了（{last}），这一次没滚")
            time.sleep(0.4)
            return
        y1 = 560
        y2 = 560 - notches * 95
        self.rt.swipe(LIST_CENTER[0], y1, LIST_CENTER[0], y2,
                      duration_ms=320, post_delay=0.7)

    def press(self, name: str, delay: float = 0.7):
        if self.hwnd:
            from cookpetit import input as _wi
            from cookpetit import screen as _ws
            last = None
            for attempt in range(3):
                try:
                    _ws.bring_foreground(self.hwnd)
                    _wi.press_name(name)
                    time.sleep(delay)
                    return
                except OSError as e:
                    last = e
                    time.sleep(0.3)
            self.log(f"  [input] 按键被系统拒了（{last}），跳过 {name}")
            time.sleep(delay)
            return
        try:
            self.rt.press_key(name, post_delay=delay)
        except Exception:
            time.sleep(delay)

    def esc(self):
        self.press("esc", 0.7)

    # ── 各界面动作 ────────────────────────────────────────
    def act_scene(self):
        """主场景：按 F 打开烹饪台。

        ⚠️ 重开烹饪界面时，游戏会**默认回到「简单」分类**。
        2026-12-07 的坑：跳过一张卡按了 ESC，结果 ESC 把整个烹饪界面也关了，
        回主场景 → 按 F → 又回到简单 → 刚切好的招牌白切了。
        表现就是日志里反反复复「简单扫完 → 切到招牌 → 又简单」。
        所以打开之后要把记着的分类切回去。
        """
        self.log("  [scene] 按 F 打开烹饪界面")
        self.press("f", 2.2)
        if self.pending_tab:
            target = self.pending_tab
            self.pending_tab = 0
            if self.switch_tab(target):
                self.tab = target
                self.tabs_swept.discard(target)
                self.attempted.clear()
                self.scroll_count = 0
                self.tab_fail = 0
                self.last_sig = None
                self.log(f"  [tab] 重开后按计划切到「{TAB_NAMES[target - 1]}」")
                return
        if self.tab and self.tab != 1:
            if self.switch_tab(self.tab):
                self.tabs_swept.discard(self.tab)
                self.log(f"  [tab] 重开界面会回到「简单」，切回「{TAB_NAMES[self.tab - 1]}」")

    # ── 分类条 ────────────────────────────────────────────
    def tab_locked(self, frame=None) -> bool:
        """当前分类还没解锁（宴客要烹饪能力 8 级）。"""
        f = frame if frame is not None else self.grab()
        try:
            hits = self.rt.ocr(frame=f)
        except Exception:
            return False
        return any(any(k in h.text for k in TAB_LOCK_WORDS)
                   for h in hits if getattr(h, "text", None))

    def switch_tab(self, target: int, frame=None) -> bool:
        """切到第 target 个分类。返回是否真的切过去了。

        选中的标签会把右边整体推走，所以任何一个槽位的绝对坐标都只对
        "当前选中项"成立。改成相对挪：往后点当前块右界外面一格，
        往前点当前块左界外面一格，一次一格，每步重新看一眼。
        """
        for _ in range(4):
            f = frame if frame is not None else self.grab()
            frame = None
            cur = tab_index(f)
            hl = tab_highlight(f)
            if cur == 0 or not hl:
                # 认不出高亮块（画面暗了/被浮层挡了/失焦变灰）时，别直接放弃 ——
                # 用记着的分类 + 固定位置表兜底。以前这里一 return False，
                # 整个"换分类"就静默失效，于是永远停在简单页（老大 2026-12-07 看到的）。
                cur = self.tab or 1
                hl = (TAB_HL_LEFT[cur - 1], TAB_HL_LEFT[cur - 1] + TAB_HL_W)
                self.log(f"  [tab] 高亮块没认出来，按记录的「{TAB_NAMES[cur - 1]}」估算位置")
            if cur == target:
                return True
            step = 1 if target > cur else -1
            x = int(hl[1] + TAB_SLOT_W * 0.5) if step > 0 else int(hl[0] - TAB_SLOT_W * 0.5)
            y = int(TAB_BAR[1] + TAB_BAR[3] * 0.5)
            self.click(x, y, 0.9)
        return tab_index(self.grab()) == target

    def next_tab(self) -> bool:
        """当前分类扫完了，换下一个（简单 → 招牌 → 宴客）。"""
        cur = tab_index(self.grab()) or self.tab
        self.tabs_swept.add(cur)
        self.log(f"  [tab] 「{TAB_NAMES[cur - 1] if 1 <= cur <= 3 else cur}」扫完")
        for t in range(cur + 1, len(TAB_NAMES) + 1):
            if t in self.tabs_swept:
                continue
            if not self.switch_tab(t):
                self.log(f"  [tab] 切不过去「{TAB_NAMES[t - 1]}」")
                continue
            if self.tab_locked():
                self.log(f"  [tab] 「{TAB_NAMES[t - 1]}」还没解锁，跳过")
                self.tabs_swept.add(t)
                continue
            self.tab = t
            self.tabs_swept.discard(t)
            self.tab_fail = 0
            self.scroll_count = 0
            self.attempted.clear()
            self.last_sig = None
            self.scroll_misses = 0
            self.log(f"  [tab] 切到「{TAB_NAMES[t - 1]}」")
            return True
        return False

    def act_list(self):
        """列表：找待掌握 → 点开；本分类扫完了就换下一个分类。

        实测（2026-12-05）：「? 待掌握」角标贴在卡片**左下角**，
        卡片中心 ≈ (角标.x + 70, 角标.y - 3)。
        以前写成 y - h*1.25（往上偏 50 像素），一直点到上一张卡，
        所以才会反复循环同一道菜。
        「招牌」页的角标贴在卡片**下方**，2026-12-07 实测同一份模板照样匹配
        （0.92~0.94），同一套偏移也能点中卡片，不用另做模板。
        """
        # 这个分类连着 8 道都做不了，就别在这儿死磕了 —— 先换下一个页签。
        # 以前没有这道闸：简单页剩下十来道全是缺料的，它就把整轮耗在同一个页签上，
        # 招牌那 43 道一眼都没看（老大 2026-12-07 说的"只会在简单里找"就是这个）。
        if self.tab_fail >= 8:
            self.log(f"  [tab] 「{TAB_NAMES[self.tab - 1] if 1 <= self.tab <= 3 else self.tab}」"
                     f"连着 {self.tab_fail} 道做不了，换下一个分类")
            if self.next_tab():
                self.tab_fail = 0
                return "switched_tab"
            self.tab_fail = 4        # 没换成：降一点，别每步都撞一次

        frame = self.grab()
        tags = find_marks(frame, self.tpl, 0.72)
        for x, y, w, h, _sc in tags:
            key = (self.tab, x // 25, y // 25)
            if key in self.attempted:
                continue
            self.attempted.add(key)
            self.click(x + 70, y - 3, 0.8)
            return "picked"

        self.attempted.clear()
        # 本屏一张待掌握都没有：先往下滚；滚到底（画面不再变）才换分类。
        # 以前这里是无条件 scroll + 25 步无进展就停 —— 简单页还剩一堆时看着挺正常，
        # 一旦简单做完就原地滚到天荒地老，招牌那 43 道它压根不知道存在。
        sig = list_signature(frame)
        if self.last_sig is not None and float(np.abs(sig - self.last_sig).mean()) < 1.5:
            self.scroll_misses += 1
        else:
            self.scroll_misses = 0
        self.last_sig = sig
        # 滚了 8 次还没找到能做的，就是真到底了（或者这分类压根没有待掌握的）。
        # 光靠"画面没变"判断不保险：列表有呼吸动画/光照变化，帧差永远不为 0，
        # 实测滚到底之后画面还在微微变，scroll_misses 一直归零 → 永远不换分类。
        if self.scroll_misses >= 2 or self.scroll_count >= 8:
            self.scroll_misses = 0
            self.scroll_count = 0
            if self.next_tab():
                return "switched_tab"
            self.log("  三个分类都没有能做的了")
            return "end_of_list"
        self.scroll(3)
        self.scroll_count += 1
        return "scrolled"


    def act_popup(self):
        """浮层：读菜名 → 看按钮 → 探索 或 跳过。"""
        recipe, name, score = self.read_popup_name(self.grab())
        if not recipe:
            self.log(f"  [popup] OCR「{name}」未匹配，退出")
            self.esc()
            return
        if recipe["id"] in self.failed:
            self.log(f"  [popup] {recipe['name']} 已判定做不了，跳过")
            self.tab_fail += 1
            # 这个分类连跳 8 张都做不了：别再一张张点了，
            # 挂上"下次要切到下一个分类"，ESC 退出去让 act_scene 重新开界面时切过去。
            # 浮层关不掉（点空白无效，ESC 会连界面一起关），所以只能走这条路。
            if self.tab_fail >= 8:
                self.pending_tab = min(len(TAB_NAMES), (self.tab or 1) + 1)
                self.tab_fail = 0
                self.log(f"  [tab] 连跳 8 张都做不了，退出界面换「{TAB_NAMES[self.pending_tab - 1]}」")
                self.esc()
                self.current = None
                return
            self._skip_card()
            return
        self.current = recipe
        frame = self.grab()
        btn, box = self.find_button(frame)
        self.log(f"  [popup] {recipe['name']}（{score:.2f}）按钮「{btn}」box={box}")
        if "探索菜肴" in btn and box:
            cx = box[0] + box[2] // 2
            cy = box[1] + box[3] // 2
            self.log(f"      → 点 ({cx},{cy})")
            self.click(cx, cy, 2.6)     # 进探索界面有转场动画，1.4 秒不够
            if os.environ.get("COOK_DEBUG"):
                try:
                    cv2.imencode(".png", self.grab())[1].tofile(
                        str(ROOT / "logs" / f"dbg_popup_{int(time.time())}.png"))
                except Exception:
                    pass
            self.log(f"      → 点击后 page()={self.page()}")
            self.phase = "exploring"
        else:
            self.esc()
            self.current = None

    # ── 放料 ──────────────────────────────────────────────
    SLOT_ROI = (60, 110, 380, 90)
    CATEGORY_ROI = (85, 176, 190, 40)   # 「· 全部 / · 谷物」那行字

    def slot_signature(self, frame):
        x, y, w, h = self.SLOT_ROI
        return frame[y:y + h, x:x + w].astype(np.float32)

    def read_category_name(self, frame=None) -> str:
        """读分类栏顶部当前类别名（点分类后这里会变）。"""
        f = frame if frame is not None else self.grab()
        try:
            hits = self.rt.ocr(frame=f, roi=self.CATEGORY_ROI)
        except TypeError:
            hits = self.rt.ocr(frame=f)
        txt = "".join(h.text for h in hits if getattr(h, "text", None))
        return txt.strip("·*・ \t\r\n")

    def map_categories(self) -> dict:
        """依次点 7 个分类图标，读顶部标题，建成 {类别名: (x, y)}。

        配方的 rawText 就是这个标题（「谷物」「水果/鲜花」…），
        所以不必硬编码「哪个 y 是什么」，运行时问游戏自己。
        """
        out: dict[str, tuple[int, int]] = {}
        for y in CATEGORY_YS:
            self.click(CATEGORY_X, y, 0.75)
            name = self.read_category_name()
            if name:
                out[name] = (CATEGORY_X, y)
            self.log(f"      分类 y={y} → 「{name}」")
        self.click(*ALL_CATEGORY, 0.5)
        return out

    def _cell_match(self, frame, point, cands):
        """单格最佳匹配（alpha 遮罩，忽略背景色）。"""
        cx, cy = point
        half = 40
        x0, y0 = max(0, cx - half), max(0, cy - half)
        patch = frame[y0:y0 + half * 2, x0:x0 + half * 2]
        if patch.size == 0:
            return 0.0, None
        best_sc, best_label = 0.0, None
        for label, tpl, mask in cands:
            th, tw = tpl.shape[:2]
            for scale in (1.0, 0.9, 1.1, 0.8, 1.2):
                nw, nh = max(8, int(tw * scale)), max(8, int(th * scale))
                if nh > patch.shape[0] or nw > patch.shape[1]:
                    continue
                tt = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
                mm = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                try:
                    res = cv2.matchTemplate(patch, tt, cv2.TM_CCORR_NORMED, mask=mm)
                except cv2.error:
                    continue
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                _, sc, _, _ = cv2.minMaxLoc(res)
                if sc > best_sc:
                    best_sc, best_label = float(sc), label
        return best_sc, best_label

    def placed_slots(self, frame=None, total: int = 2) -> int:
        """已放材料个数 = 非空槽数量。"""
        frame = frame if frame is not None else self.grab()
        return sum(1 for i in range(total) if not is_empty_slot(frame, i))

    # 网格格子的空/有料判据（实测：空格是浅灰白圆 H≈28 S≈26 V≈234）
    @staticmethod
    def _cell_info(frame, pt):
        """返回 (是否空格, 饱和度S)。

        S 越低说明底色越淡 —— 紫底（高品质）S 高，灰白底（基础品质）S 低。
        老大 2026-12-05 提醒：优先用低品质食材，别拿紫的一直往里试。
        """
        cx, cy = pt
        patch = frame[max(0, cy - 20):cy + 20, max(0, cx - 20):cx + 20]
        if patch.size == 0:
            return True, 255.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        s = float(hsv[:, :, 1].mean())
        v = float(hsv[:, :, 2].mean())
        return (s < 40 and v > 215), s

    @staticmethod
    def _cell_quality(frame, pt) -> str:
        """判断格子：'empty' 空 / 'base' 基础（米色底）/ 'colored' 高级（紫底或金底）。

        **不再区分紫色和金色** —— 老大 2026-12-05 看过客户端后确认：
        金色和紫色彩底看着没区别，都是「好东西」。所以只分两种：
          - 米色/浅色底（H 15~50、S<55、V>180）  → base，随便用
          - 其他任何彩色底                        → colored，严格模式下不碰

        踩过的两个坑（都记在这儿，别再走回头路）：
          1. 看「中心平均色」→ 食材颜色把判断带偏，蓝紫色的鱼被当成高级跳过；
          2. 看「圆环平均色」→ 紫底 H≈144 和米色 H≈25 一平均变 H≈100，谁都不像。
        所以现在只问一件事：**这个格子里的底色，像不像米色**。
        """
        cx, cy = pt

        # 1) 有没有东西
        #    只看亮度会误判：白鱼、浅色蟹的中心也很亮，会被当成空格跳过
        #    （老大 2026-12-05 「材料明明有却过掉」就是这原因）。
        #    真正的区别是**颜色方差**：空格是纯色圆 σV≈9~26，有料有图案 σV≈27~53。
        core = frame[max(0, cy - 15):cy + 15, max(0, cx - 15):cx + 15]
        if core.size == 0:
            return "empty"
        core_hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        c_s = float(core_hsv[:, :, 1].mean())
        c_v = float(core_hsv[:, :, 2].mean())
        c_sv = float(core_hsv[:, :, 2].std())
        if c_sv < 26 and c_s < 45 and c_v > 205:
            return "empty"

        # 2) 只认「高级」，其余一律当普通食材（老大 2026-12-07 定的思路）
        #
        # 原来这里是「问它像不像米色 → 像就算基础」，等于**列举普通色**。
        # 结果底圈换了颜色（青蓝、灰白…）就一个都不命中，全被判成高级跳过 ——
        # 老大号上摆着 10 个番茄、程序报"没有食材"，就是这么来的。
        # 反过来问就稳了：**只有紫和金算高级，别的颜色全算普通**，
        # 以后游戏再加底色也不用改这里。
        #
        # 实测（1280×720 基准）：
        #   紫 HSV≈(144,49,165)   金 HSV≈(21,182,211)
        #   青蓝 HSV≈(93,75,187)  浅米白 HSV≈(28,26,236)  灰白 HSV≈(30,6,203)
        r = 27
        patch = frame[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
        if patch.ndim != 3 or patch.shape[0] != 2 * r or patch.shape[1] != 2 * r:
            return "colored"
        yy, xx = np.ogrid[:2 * r, :2 * r]
        dist = np.sqrt((xx - r) ** 2 + (yy - r) ** 2)
        ring = (dist >= 21) & (dist <= 26)       # 只看最外圈：底色在那儿，图标够不着
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        purple = cv2.inRange(hsv, np.array([128, 30, 110]), np.array([165, 90, 190]))   # 紫，V 有上限
        gold = cv2.inRange(hsv, np.array([14, 175, 185]), np.array([28, 255, 255]))     # 金
        total = int(ring.sum()) or 1
        p_ratio = float((purple[ring] > 0).sum()) / total
        g_ratio = float((gold[ring] > 0).sum()) / total
        # 紫、金分开返回（老大 2026-12-07：有的配方**必须**用紫色，混一起就没法挑了）
        if p_ratio >= 0.30:
            return "purple"
        if g_ratio >= 0.45:
            return "gold"
        return "base"

    @staticmethod
    def _cell_empty(frame, pt) -> bool:
        return CookingRunner._cell_quality(frame, pt) == "empty"

    @staticmethod
    def _match_icon(frame, pt, imgs) -> float:
        """单格与一张食材图比对的最高分。imgs = [(bgr, alpha)]"""
        cx, cy = pt
        patch = frame[max(0, cy - 26):cy + 26, max(0, cx - 32):cx + 32]
        if patch.size == 0 or not imgs:
            return 0.0
        best = 0.0
        for bgr, al in imgs:
            th, tw = bgr.shape[:2]
            for s in (0.34, 0.40, 0.46, 0.52, 0.58, 0.64, 0.70):
                nw, nh = max(8, int(tw * s)), max(8, int(th * s))
                if nh > patch.shape[0] or nw > patch.shape[1]:
                    continue
                tt = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                mm = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_NEAREST)
                try:
                    res = cv2.matchTemplate(patch, tt, cv2.TM_CCORR_NORMED, mask=mm)
                except cv2.error:
                    continue
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                _, sc, _, _ = cv2.minMaxLoc(res)
                if sc > best:
                    best = float(sc)
        return best

    # 物品详情卡：点食材会弹出，卡上明写「水生生物·海鱼」——
    # 老大 2026-12-05 提醒的，比猜图标可靠一万倍，直接读它。
    DETAIL_ROI = (400, 118, 280, 300)

    def read_detail(self, frame=None) -> str:
        f = frame if frame is not None else self.grab()
        try:
            hits = self.rt.ocr(frame=f, roi=self.DETAIL_ROI)
        except TypeError:
            hits = self.rt.ocr(frame=f)
        return " ".join(h.text for h in hits if getattr(h, "text", None))

    def _slot_center(self, i: int) -> tuple[int, int]:
        x, y, w, h = slot_roi(i)
        return x + w // 2, y + h // 2

    @staticmethod
    def _match_class(name: str, ids: list[str]) -> bool:
        """分类器输出名 → 是否满足这个槽要的东西。

        ing__<食材id>      植物食材，直接比 id
        crops__<编号>      同一食材的某个品质（一般/巨型/特级），查别名表还原成食材 id
        creatures__<编号>  生物，查 CREATURE_SETS 判断它属不属于要的类别
                           （海鱼 / 淡水鱼 / 海鲜 / 虾 / 蟹 / 龙虾 / 贝 / 海胆）
        """
        if name.startswith("ing__"):
            return name[5:] in ids
        if name.startswith("crops__"):
            return CROP_ALIASES.get(name) in ids
        if name.startswith("creatures__"):
            cid = name.split("__", 1)[1]
            for target in ids:
                pool = CREATURE_SETS.get(target)
                if pool and cid in pool:
                    return True
        return False

    def fill_by_recipe(self, recipe) -> bool:
        """按配方放料，分两类处理（2026-12-05 定稿）。

        类别槽（海鲜/谷物/水果/蔬菜/鱼类/鲜花…）：
            **不读详情卡**。分类栏一筛，点第一个有货的格子就完事 ——
            同类任意一个都对。之前对每个槽都读详情卡，结果配方写「海鲜」、
            卡上写「甲壳动物·虾」，字面对不上，把有货的虾蟹全跳过去了。

        具体食材槽（小麦/番茄/海鱼/虾类…）：
            读详情卡按名字确认（卡上写「水生生物·海鱼」，够准）。

        品质：基础优先，实在没有才用紫的，最后才是金的（老大定）。
        """
        slots = recipe.get("slots") or []
        total = len(slots)
        if not isinstance(getattr(self, "cats", None), dict) or not self.cats:
            self.log("  [explore] 探测分类栏…")
            self.cats = self.map_categories()

        # 先清空残留材料：上一个槽里可能还留着错的鱼，
        # 不清掉的话脚本会"已有材料，跳过"，最后做出一道错菜。
        for k in range(total):
            if not is_empty_slot(self.grab(), k):
                self.log(f"      清掉槽{k + 1} 的残留材料")
                self.click(*self._slot_center(k), 0.6)

        placed = 0                       # 已经就位的槽数（自己数，别靠角标去猜）
        for i, slot in enumerate(slots):
            if not is_empty_slot(self.grab(), i):
                self.log(f"      槽{i + 1} 已有材料，跳过")
                placed += 1
                continue

            ids = list(slot.get("ingredientIds") or [])
            raw = (slot.get("rawText") or "").strip()
            wide = any(x in WIDE_CATEGORY_IDS for x in ids)
            need_q = slot_quality_need(recipe, slot.get("id", ""))

            hit_pts = []      # 预扫结果（类别槽 / 没有分类器时是空的，别让它未定义）
            scrolled = 0      # 这次为找料往下翻了几屏（同上，别让它未定义）

            # 0) 同一个配方里前面已经为这个东西找到过格子？直接复用，不再让模型认一遍。
            hint = self.cell_hint.get(tuple(ids))
            if hint and not wide:
                _b = self.grab()
                self.click(*hint, 0.9)
                if slot_changed(_b, self.grab(), i):
                    check = ""
                    for _t in range(3):
                        check = self.read_detail()
                        if check.strip():
                            break
                        time.sleep(0.3)
                    aliases0 = []
                    for iid0 in ids:
                        aliases0 += (ING_NAMES.get(iid0) or {}).get("match", [])
                    if not aliases0:
                        aliases0 = [raw]
                    if any(a and a in check for a in aliases0):
                        self.log(f"      槽{i + 1}「{raw}」← 复用上一槽的格子 ({hint[0]},{hint[1]})")
                        placed += 1
                        continue
                    self.log(f"      槽{i + 1}「{raw}」复用格子但卡上写「{check}」，取出重找")
                    self.click(*self._slot_center(i), 0.5)
            allow_q = allowed_qualities(need_q)
            if need_q:
                self.log(f"      槽{i + 1}「{raw}」配方要求 {need_q} 品质，只在这一档里挑")

            # 1) 分类缩小范围
            cat_pos = None
            for iid in ids:
                want = ID_TO_CATNAME.get(iid)
                if not want:
                    continue
                for cn, pos in self.cats.items():
                    if want in cn or cn.startswith(want):
                        cat_pos = pos
                        break
                if cat_pos:
                    break
            if cat_pos:
                self.click(*cat_pos, 0.85)
            else:
                # 分类栏没有对应项（奶/肉/蘑菇/蛋），只能在全部分里靠详情卡认
                wide = False
                self.log(f"      槽{i + 1}「{raw}」无对应分类，在全部分里逐个认")

            # 1.5) 先用分类器快速扫一遍：这一屏压根没有目标食材，就别一个个试了
            #      （老大号上没有小麦这种菜，之前会把整屏点一遍才认输）
            if self.cls is not None and not wide:
                # 预扫要看**好几屏**：背包一屏才 20 格，海鱼、紫土豆这种常常排在后面。
                # 以前只扫当前一屏就判"没有"，于是明明有料也会换菜
                # （2026-12-07：老大号上 67 种海鱼，它照样报「海鱼整屏没有」）。
                frame = self.grab()
                for _sweep in range(5):
                    frame = self.grab()
                    hit_pts = []
                    for pt in bag_points():
                        if self._cell_empty(frame, pt):
                            continue
                        half = 32
                        cell = frame[max(0, pt[1] - half):pt[1] + half,
                                     max(0, pt[0] - half):pt[0] + half]
                        if cell.shape[0] != 2 * half or cell.shape[1] != 2 * half:
                            continue
                        try:
                            cname, cprob = self.cls.predict(cell)
                        except Exception:
                            continue
                        if cprob >= 0.20 and self._match_class(cname, ids)                                 and self._cell_quality(frame, pt) in allow_q:
                            hit_pts.append((pt, cname, cprob))
                    if hit_pts:
                        break
                    self.scroll(4)          # 这一屏没有，往下翻
                    scrolled += 1
                    frame = self.grab()
                # 翻过屏就别想"滚回顶部刚好对齐"了 —— 滚轮有惯性、还会被系统吞，
                # 位置一定漂。所以**本次就用现在这一屏**的坐标去点，
                # 等这个槽放完了再统一滚回顶部（见下面）。
                # 2026-12-07：槽3 明明扫到 2 个候选，挑格子却说"本屏没有可用格"，
                # 就是滚回去没对上，白白把菜换掉。
                if not hit_pts:
                    # 分类器没认出来 ≠ 这里没有。**详情卡上写着名字**，
                    # 逐个点一下就能确认（2026-12-07 亲眼验证：格子上的红角标
                    # 会把图标压花，模型认成生物 0.43，但点一下照样能放进槽里，
                    # 卡上明明白白写着「小麦 / 谷类作物」）。
                    # 所以只在"这一屏没几样东西"时才逐个读卡，不然太慢。
                    empties = 0
                    for pt in bag_points():
                        if not self._cell_empty(frame, pt):
                            empties += 1
                    if empties == 0 or empties > 6:
                        self.log(f"      槽{i + 1}「{raw}」翻了 {scrolled + 1} 屏都没有"
                                 f"（品质要求 {need_q or '不限'}，非空 {empties} 格），换菜")
                        self.click(*ALL_CATEGORY, 0.4)
                        return False
                    self.log(f"      槽{i + 1}「{raw}」分类器没认出来，"
                             f"只有 {empties} 格，逐个读卡确认")
                    hit_pts = [(pt, "", 0.0) for pt in bag_points()
                               if not self._cell_empty(frame, pt)]
                self.log(f"      槽{i + 1}「{raw}」扫到 {len(hit_pts)} 个候选"
                         + (f"（翻了 {scrolled} 屏）" if scrolled else ""))

            # 2) 挑格子：预扫给过坐标就用它，别重新按网格算（位置可能已经漂了）
            ok = False
            for _round in range(3):
                frame = self.grab()
                cells = []
                if hit_pts:
                    for pt, _cn, _cp in hit_pts:
                        q = self._cell_quality(frame, pt)
                        if q != "empty" and q in allow_q:
                            cells.append((pt, q))
                if not cells:
                    for pt in bag_points():
                        q = self._cell_quality(frame, pt)
                        if q == "empty" or q not in allow_q:
                            continue
                        cells.append((pt, q))
                cells.sort(key=lambda c: QUALITY_RANK.get(c[1], 9))
                if not cells:
                    self.log(f"      槽{i + 1} 本屏没有可用格，滚一屏")
                    self.scroll(4)
                    continue

                for pt, q in cells:
                    if wide:
                        # 类别槽：点了就对，只看槽位变没变
                        _before = self.grab()
                        self.click(*pt, 0.9)
                        if slot_changed(_before, self.grab(), i):
                            self.log(f"      槽{i + 1}「{raw}」← ({pt[0]},{pt[1]}) {q}")
                            ok = True
                            break
                        self.click(*self._slot_center(i), 0.5)
                    else:
                        # 具体食材：先让分类器看一眼
                        # 关键：认出「不是我要的」就直接跳过，不要再去点开详情卡
                        # ——之前少了这个分支，每一条鱼都要点开看一遍，慢得要命。
                        if self.cls is not None:
                            half = 32
                            cell = frame[max(0, pt[1] - half):pt[1] + half,
                                         max(0, pt[0] - half):pt[0] + half]
                            if cell.shape[0] == 2 * half and cell.shape[1] == 2 * half:
                                try:
                                    cname, cprob = self.cls.predict(cell)
                                except Exception:
                                    cname, cprob = "", 0.0
                                if cprob >= 0.45:
                                    if self._match_class(cname, ids):
                                        # top1 就是目标 → 放进去，再读一次卡确认
                                        _before = self.grab()
                                        self.click(*pt, 0.9)
                                        if slot_changed(_before, self.grab(), i):
                                            check = ""
                                            for _t in range(3):
                                                check = self.read_detail()
                                                if check.strip():
                                                    break
                                                time.sleep(0.3)
                                            aliases2 = []
                                            for iid2 in ids:
                                                aliases2 += (ING_NAMES.get(iid2) or {}).get("match", [])
                                            if not aliases2:
                                                aliases2 = [raw]
                                            if any(a and a in check for a in aliases2):
                                                self.log(f"      槽{i + 1}「{raw}」← ({pt[0]},{pt[1]}) "
                                                         f"认出 {cname}（{cprob:.2f}）已核对")
                                                self.cell_hint[tuple(ids)] = (pt[0], pt[1])
                                                ok = True
                                                break
                                            self.log(f"      槽{i + 1} 认成 {cname} 但卡上写「{check}」，取出")
                                        self.click(*self._slot_center(i), 0.5)
                                    # 认出来了但 top1 不是目标 → 跳过这一格，不读卡
                                    continue
                        # 只有分类器没把握（<0.80）才退回读详情卡
                        self.click(*pt, 0.9)
                        detail = ""
                        for _try in range(3):        # 卡不一定马上弹出来，读不到就再等一拍
                            detail = self.read_detail()
                            if detail.strip():
                                break
                            time.sleep(0.35)
                        # 用「食材/类别 → 关键词」表匹配（表由 tools/build_ingredient_names.py 生成）
                        # 例：配方「谷物」→ 关键词 [谷物, 谷类作物, 小麦, 水稻, 玉米]
                        #     详情卡「水稻 / 谷类作物」→ 命中
                        aliases = []
                        for iid in ids:
                            aliases += (ING_NAMES.get(iid) or {}).get("match", [])
                        if not aliases:
                            aliases = [re.sub(r"[（(][^）)]*[)）]", "", raw).replace("类", "").strip()]
                        exclude = (ING_NAMES.get(ids[0]) or {}).get("exclude", []) if ids else []
                        hit = any(a and a in detail and not any(x in detail for x in exclude)
                                  for a in aliases)
                        if hit and not is_empty_slot(self.grab(), i):
                            self.log(f"      槽{i + 1}「{raw}」← ({pt[0]},{pt[1]}) {q}「{detail}」")
                            ok = True
                            break
                        self.click(*self._slot_center(i), 0.5)
                if ok:
                    placed += 1
                    break
                self.scroll(4)

            if ok and scrolled:
                # 这个槽放好了、而且刚才翻过屏 → 现在统一滚回顶部，
                # 让下一个槽从一个确定的位置开始扫
                for _ in range(10):
                    self.scroll(-4)
                    time.sleep(0.15)

            if not ok:
                self.log(f"      槽{i + 1}「{raw}」没找到可用食材，换菜")
                self.click(*ALL_CATEGORY, 0.4)
                return False

        self.click(*ALL_CATEGORY, 0.4)
        self.log(f"      放料结束：{placed}/{total}")
        return placed >= total

    def _slot_center(self, i):
        x, y, w, h = slot_roi(i)
        return x + w // 2, y + h // 2

    def act_explore(self):
        """探索界面：切厨具 → 全部里找材料 → 开始烹饪。"""
        if not self.current:
            self.esc()
            return
        recipe = self.current
        if self.phase == "exploring":
            utensil = recipe.get("utensilId")
            if utensil:
                label = UTENSIL_LABEL.get(utensil, utensil)
                self.click(*UTENSIL_BTN, 0.7)
                pt = locate_utensil(self.grab(), utensil)
                if pt is None:                    # 面板展开有动画，再等一拍重认一次
                    time.sleep(0.5)
                    pt = locate_utensil(self.grab(), utensil)
                if pt is None:
                    pt = UTENSIL_CELLS.get(utensil)
                    self.log(f"  [explore] 厨具 {label} 图标没认出来，走兜底坐标")
                if pt:
                    self.click(*pt, 0.9)
                    self.log(f"  [explore] 厨具 {label} @ ({pt[0]},{pt[1]})")
                else:
                    self.log(f"  [explore] 面板里没有「{label}」这一格，跳过切厨具")
            self.phase = "placing"

        if not self.fill_by_recipe(recipe):
            self.log("  [explore] 按配方放不了，换下一道")
            if self.current:
                self.failed.add(self.current["id"])
                self.tab_fail += 1
            self.esc()
            self.phase = "idle"
            self.current = None
            return

        frame = self.grab()
        btn, box = self.find_button(frame)
        if "开始烹饪" in btn and box:
            self.log("  [explore] 开始烹饪")
            self.click(box[0] + box[2] // 2, box[1] + box[3] // 2, 1.2)
            self.phase = "cooking"
        else:
            self.log(f"  [explore] 按钮「{btn or '无'}」，退出")
            # 按钮不是「开始烹饪」= 料压根没配齐。这道菜必须记进 failed，
            # 否则回到列表又点它、又探一遍、又"食材不足"，十几遍原地打转
            # （2026-12-07 实测就是这么卡死的）。
            if self.current and ("不足" in btn or "达到" in btn or not btn):
                self.failed.add(self.current["id"])
                self.tab_fail += 1
            self.esc()
            self.phase = "idle"
            self.current = None

    def _skip_card(self):
        """跳过这张卡。

        两条路，按优先级来：
          1) 界面还开着，就点**下一张待掌握的卡**把浮层换掉 —— 不退出界面。
             （ESC 会把整个烹饪界面一起关掉，然后还得按 F 重开，
               看起来就像在反复开关烹饪台，老大 2026-12-07 亲眼看出来的。）
          2) 这一屏已经没有没试过的卡了 → 才 ESC 退出，让 act_list 去滚/换分类。
        """
        frame = self.grab()
        tags = find_marks(frame, self.tpl, 0.75)
        for x, y, w, h, _sc in tags:
            key = (self.tab, x // 25, y // 25)
            if key in self.attempted:
                continue
            self.attempted.add(key)
            self.click(x + w // 2, y + h // 2 - 6, 0.6)
            self.current = None
            return
        # 这一屏的卡都试过了 → 退出界面，交给 act_list 滚动 / 换分类
        self.attempted.clear()
        self.esc()
        self.current = None
        self.scroll(3)
        self.current = None

    def act_result(self):
        """探索成功 / 新菜对话 / 获得物品：点掉，回列表。

        实测：做成功后游戏会弹「第一次做出 XXX 了，在禾夏…」的对话，
        ESC 关不掉，必须点。点够次数再回去找列表。
        """
        if self.current:
            self.log(f"  [result] ✅ {self.current['name']}")
            self.done.append(self.current["name"])
            self.current = None
        self.phase = "idle"
        for _ in range(10):
            self.click(*SAFE_POINT, 0.9)
            p = self.page()
            if p == "cook_list":
                return
            if p not in ("cook_result", "item_card", "unknown"):
                return

    def act_unknown(self):
        """不认识：先等一拍（很可能是转场动画），再看是不是对话/物品卡，最后才 ESC。"""
        time.sleep(0.9)
        p = self.page()
        if p != "unknown":
            self.log(f"  [unknown] 缓一拍后是 {p}")
            return
        texts = self.texts()
        if any(k in t for t in texts
               for k in ("点击屏幕继续", "第一次做出", "获得", "这似乎是")):
            self.click(*SAFE_POINT, 0.9)
            return
        self.log("  [unknown] 等过仍不认识，按 ESC")
        self.esc()

    # ── 主循环 ────────────────────────────────────────────
    def run(self, max_recipes: int = 8, max_rounds: int = 5) -> list[str]:
        self.max_recipes = max_recipes
        try:
            STOP_FLAG.unlink(missing_ok=True)     # 清掉上次留下的停止标记
        except Exception:
            pass
        try:
            return self._run(max_recipes, max_rounds)
        except Stopped:
            self.log("  收到停止指令，收工（鼠标键盘已放开）")
            return self.done

    def _run(self, max_recipes: int, max_rounds: int) -> list[str]:
        for round_no in range(max_rounds):
            lv = self.read_level()
            self.log(f"\n=== 第 {round_no + 1} 轮 · {lv} ===")
            idle_steps = 0
            for _ in range(self.MAX_STEPS):
                if len(self.done) >= max_recipes:
                    return self.done
                page = self.page()
                before = len(self.done)
                before_failed = len(self.failed)
                if page == "cook_list":
                    cur = tab_index(self.grab())
                    if cur:
                        self.tab = cur
                    st = self.act_list()
                    if st == "end_of_list":
                        return self.done
                    if st in ("picked", "scrolled", "switched_tab"):
                        idle_steps = 0
                        continue
                elif page == "cook_popup":
                    self.act_popup()
                elif page == "cook_explore":
                    self.act_explore()
                elif page in ("cook_result", "item_card"):
                    self.act_result()
                elif page == "scene":
                    self.act_scene()
                else:
                    self.act_unknown()
                # 「认定这道做不了」也是实打实的进展：跳过之后不会再回来，
                # 累计的 failed 就是走过的路。以前只认 done，于是一路"跳过跳过跳过"
                # 被当成原地踏步，还没滚到有料的菜就先被 idle 掐掉了。
                if len(self.done) > before or len(self.failed) > before_failed:
                    idle_steps = 0
                else:
                    idle_steps += 1
                    if idle_steps > 60:
                        self.log(f"  连续无进展，停止（分类 {TAB_NAMES[self.tab-1] if 1<=self.tab<=3 else self.tab}，"
                                 f"已跳过 {len(self.failed)} 道）")
                        return self.done
            lv2 = self.read_level()
            if lv2 and lv2 != lv:
                self.log(f"  等级变化 {lv} → {lv2}，重新扫描")
        return self.done
