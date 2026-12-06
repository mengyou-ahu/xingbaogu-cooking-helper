"""验证 templates/ 里的官方图标，跟游戏背包格子里的图是否一致。

正确做法（之前踩过的坑）：
  - 不能把「60×60 带圆底的整格」直接缩放到模板尺寸去比，对齐必然错
  - 要在格子中心取一小块（66×66），拿模板做**多尺度**匹配，取最高分
  - 圆底不参与比较，只看图形本身

输出：每一格的「最佳模板 + 分数」。分数普遍 >0.9 就说明是同一套图。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"F:\CookPetit")
TPL = ROOT / "templates"
SHOT = ROOT / "calib" / "explore_base.png"

# 基准网格（1280×720）
BAG_X0, BAG_Y0 = 142, 245
BAG_STEP_X, BAG_STEP_Y = 75, 63
COLS, ROWS = 4, 4
SCALES = (0.30, 0.35, 0.40, 0.45, 0.50, 0.56, 0.62, 0.70)


def imread_any(path) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def load_templates() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """[(名字, BGR, alpha遮罩)] —— 必须带遮罩，否则圆底会把分数拉低。"""
    out = []
    for sub in ("creatures", "crops", "flowers", "ingredients/base"):
        d = TPL / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.png")):
            img = imread_any(p)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                bgr, alpha = img[:, :, :3], img[:, :, 3]
            else:
                bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                alpha = np.full(bgr.shape[:2], 255, np.uint8)
            out.append((f"{sub}/{p.stem}", bgr, alpha))
    return out


def best_in_cell(frame: np.ndarray, cx: int, cy: int,
                 tpls: list[tuple[str, np.ndarray, np.ndarray]], half: int = 33):
    """带 alpha 遮罩的匹配 —— 只比图形本身，不让圆底干扰。"""
    patch = frame[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
    if patch.size == 0:
        return "", 0.0
    best_name, best = "", 0.0
    for name, tpl, alpha in tpls:
        th, tw = tpl.shape[:2]
        for s in SCALES:
            nw, nh = max(8, int(tw * s)), max(8, int(th * s))
            if nh > patch.shape[0] or nw > patch.shape[1]:
                continue
            tt = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_NEAREST)
            try:
                res = cv2.matchTemplate(patch, tt, cv2.TM_CCORR_NORMED, mask=mm)
            except cv2.error:
                continue
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, sc, _, _ = cv2.minMaxLoc(res)
            if sc > best:
                best, best_name = float(sc), name
    return best_name, best


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = cv2.imread(str(SHOT))
    if frame is None:
        print(f"缺截图 {SHOT}")
        return 2
    tpls = load_templates()
    print(f"模板 {len(tpls)} 张，截图 {SHOT.name}")
    print()

    scores = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            cx = BAG_X0 + c * BAG_STEP_X
            cy = BAG_Y0 + r * BAG_STEP_Y
            name, sc = best_in_cell(frame, cx, cy, tpls)
            row.append(f"{sc:.3f}")
            scores.append(sc)
        print(f"  行{r}: " + "  ".join(row))

    scores = [s for s in scores if s > 0]
    if scores:
        arr = np.array(scores)
        print()
        print(f"  最高 {arr.max():.3f}   中位 {np.median(arr):.3f}   最低 {arr.min():.3f}")
        good = int((arr >= 0.90).sum())
        print(f"  ≥0.90 的格子：{good}/{len(arr)}")
        print()
        if np.median(arr) >= 0.85:
            print("  结论：模板跟游戏图标基本一致 → 合成训练数据可行，不用喂真实截图")
        else:
            print("  结论：差距较大 → 需要真实截图补充，或改用别的方式对齐")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
