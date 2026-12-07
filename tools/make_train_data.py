"""合成食材图标的训练数据 —— 不用人工标注，全部程序生成。

思路：
  官方图标（带 alpha）→ 贴到「米色 / 紫色 / 金色」三种格子圆底上
  → 随机缩放、旋转、亮度对比度扰动、位置抖动
  → 每类若干张，输出去 data/train/icons/<食材id>/xxxx.png

为什么可以这么干：
  2026-12-05 验证过，templates/ 里的官方图跟游戏背包格子里的图标就是同一套
  （16/16 格 ≥0.90，中位 0.98），所以合成数据能代表真实画面。

用法：
    python tools/make_train_data.py            # 全量（每类 300 张）
    python tools/make_train_data.py --per 20   # 先跑少量看效果
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"F:\CookPetit")
TPL = ROOT / "templates" / "ingredients"
TPL_ALL = ROOT / "templates"
OUT = ROOT / "data" / "train" / "icons"
MANIFEST = TPL / "manifest.json"

CELL = 64

# 三种格子底色（BGR，从游戏截图实测/推算）
PANEL = (229, 225, 203)          # 面板米色（格子外的底）
# 格子圆底的真实颜色（BGR，2026-12-07 从老大号的背包实测）。
# ⚠️ 之前以为「底色 = 基础/高级两档」，其实游戏里是**四档品质五档色**：
#     浅米白 / 灰白 / 浅青蓝 / 浅紫 / 金黄
# 而且**同一档在鱼页和蔬菜页都长得一样**（老大纠正过：「鱼还是浅白色」）——
# 不是按物品类型分色，是按品质分色。
# 既然我们只关心「图里是什么食材」、不关心它什么品质，
# 合成时就**把这几种底色全用上、随机贴**：模型从此对底圈颜色免疫。
BG = {
    "white":  (212, 234, 236),   # 普通
    "gray":   (198, 203, 203),   # 普通（偏灰）
    "cyan":   (187, 181, 132),   # 精良（浅青蓝）
    "purple": (165, 133, 159),   # 稀有（浅紫）
    "gold":   (60, 166, 211),    # 史诗（金黄）
}
BG_CHOICES = ("white", "white", "gray", "cyan", "cyan", "purple", "gold")


def imread_any(path: Path):
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


def jitter(color: tuple[int, int, int], amount: int = 10):
    return tuple(int(np.clip(c + random.randint(-amount, amount), 0, 255)) for c in color)


def make_cell(icon_bgr: np.ndarray, icon_alpha: np.ndarray, quality: str) -> np.ndarray:
    """把一张图标合成到 64×64 的格子里。"""
    cell = np.full((CELL, CELL, 3), jitter(PANEL, 6), np.uint8)

    # 1) 画格子圆底
    r = int(CELL * 0.44)
    cv2.circle(cell, (CELL // 2, CELL // 2), r, jitter(BG[quality], 12), -1, lineType=cv2.LINE_AA)

    # 2) 图标缩放 + 旋转
    scale = random.uniform(0.46, 0.78)
    h, w = icon_bgr.shape[:2]
    nw, nh = max(8, int(w * scale)), max(8, int(h * scale))
    # 图标不能超出格子（官方图有竖长条的，放大后会长过 64）
    limit = int(CELL * 0.80)
    if max(nw, nh) > limit:
        k = limit / max(nw, nh)
        nw, nh = max(8, int(nw * k)), max(8, int(nh * k))
    icon = cv2.resize(icon_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(icon_alpha, (nw, nh), interpolation=cv2.INTER_AREA)

    ang = random.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), ang, 1.0)
    icon = cv2.warpAffine(icon, M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    alpha = cv2.warpAffine(alpha, M, (nw, nh), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 3) 亮度/对比度扰动
    k = random.uniform(0.88, 1.12)
    b = random.randint(-14, 14)
    icon = np.clip(icon.astype(np.float32) * k + b, 0, 255).astype(np.uint8)

    # 4) 贴到格子中心（带 ±2px 抖动）
    ox = (CELL - nw) // 2 + random.randint(-2, 2)
    oy = (CELL - nh) // 2 + random.randint(-2, 2)
    ox = max(0, min(CELL - nw, ox))
    oy = max(0, min(CELL - nh, oy))
    roi = cell[oy:oy + nh, ox:ox + nw]
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    cell[oy:oy + nh, ox:ox + nw] = (icon.astype(np.float32) * a +
                                    roi.astype(np.float32) * (1 - a)).astype(np.uint8)

    # 5) 轻微噪声（模拟截图压缩）
    noise = np.random.normal(0, 2.0, cell.shape).astype(np.float32)
    cell = np.clip(cell.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cell


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=300, help="每类生成多少张")
    ap.add_argument("--clean", action="store_true", help="先清空旧数据")
    args = ap.parse_args()

    if args.clean and OUT.is_dir():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    # 类别设计（2026-12-05 修过一次）：
    #   · ingredients：按「食材物种」归一类 —— 同一食材的 base/purple/gold 三种外观
    #     都是它的样本。之前错按「编号」分，把"一般胡萝卜/巨型胡萝卜"拆成两类，模型学歪了。
    #   · creatures / crops / flowers：每张 PNG 独立一类，认出来再查 catalog 反推物种。
    groups: dict[str, list[tuple[Path, str | None]]] = {}

    for sub in ("creatures", "crops", "flowers"):
        d = TPL_ALL / sub
        if d.is_dir():
            for f in sorted(d.glob("*.png")):
                # 这三套图没有品质信息，底圈随机；食材那套对号入座（见下）
                groups.setdefault(f"{sub}__{f.stem}", []).append((f, None))

    if MANIFEST.is_file():
        man = json.loads(MANIFEST.read_text(encoding="utf-8"))
        crop_ids = set()
        for iid, versions in man.items():
            files = []
            for q in ("base", "purple", "gold"):
                if q in versions:
                    fp = TPL_ALL / "ingredients" / q / versions[q]["file"]
                    if fp.is_file():
                        files.append((fp, q))       # ★ 图标品质 → 底圈颜色，一一对应
                        crop_ids.add(fp.name.split("_")[0])
            if files:
                groups.setdefault(f"ing__{iid}", []).extend(files)
        # ★ 2026-12-07：把 crops__<编号> 里跟食材重复的剔掉。
        #   巨型番茄的图既是 ing__tomato 的样本、又是 crops__30222 的样品，
        #   一个模型学两个互相矛盾的标签，只会两边都学歪
        #   （实测：紫底番茄 → crops__30222，青底番茄 → creatures__43067，纯瞎认）。
        #   编号和食材的对应关系已由 ingredient manifest 表达，crops__ 这套留着只会添乱。
        dup = [k for k in list(groups) if k.startswith("crops__") and k.split("__", 1)[1] in crop_ids]
        for k in dup:
            groups.pop(k, None)
        print(f"剔除与食材重复的 crops 类 {len(dup)} 个")

    print(f"类别 {len(groups)} 个，图标 {sum(len(v) for v in groups.values())} 张")
    total = 0
    for cid, files in sorted(groups.items()):
        d = OUT / cid
        d.mkdir(parents=True, exist_ok=True)
        for n in range(args.per):
            path, fixed_q = random.choice(files)
            img = imread_any(path)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                bgr, alpha = img[:, :, :3], img[:, :, 3]
            else:
                bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                alpha = np.full(bgr.shape[:2], 255, np.uint8)
            # 底圈颜色随机铺满四种品质色 —— 只教模型「图里是什么」，不管它品质
            q = random.choice(BG_CHOICES)
            cell = make_cell(bgr, alpha, q)
            cv2.imencode(".png", cell)[1].tofile(str(d / f"{n:04d}.png"))
        total += args.per

    print()
    print(f"完成：{len(list(OUT.iterdir()))} 类 / {total} 张 → {OUT}")
    print("看一眼效果：data/train/icons/<食材>/*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
