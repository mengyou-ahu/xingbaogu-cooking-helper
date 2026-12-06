"""验证：背包格子里的真实图标，跟 templates/ 里的官方 CDN 原图差多少。

做法：
  1. 从游戏截图里切一个已知食材的格子（这里用辣椒，红得很明显）
  2. 从 templates/ 里找到辣椒的原图
  3. 缩放对齐后算几个指标：直方图相关性、结构相似度、模板匹配分

结论怎么读：
  三项都高（>0.85）→ 合成数据能训，不用喂真实截图
  有低项          → 游戏里做了额外渲染（描边/滤镜），得喂真实数据
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"F:\CookPetit")


def imread_any(path) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def load_manifest() -> dict:
    return json.loads((ROOT / "templates" / "ingredients" / "manifest.json")
                      .read_text(encoding="utf-8"))


def compare(cell_bgr: np.ndarray, tpl_bgr: np.ndarray, size=(56, 56)) -> dict:
    a = cv2.resize(cell_bgr, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(tpl_bgr, size, interpolation=cv2.INTER_AREA)

    # 1) 颜色直方图相关性（看配色像不像）
    ha = cv2.calcHist([a], [0, 1], None, [16, 16], [0, 256, 0, 256])
    hb = cv2.calcHist([b], [0, 1], None, [16, 16], [0, 256, 0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    hist = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))

    # 2) 结构相似度（灰度结构）
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu_a, mu_b = ga.mean(), gb.mean()
    va, vb = ga.var(), gb.var()
    cov = ((ga - mu_a) * (gb - mu_b)).mean()
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) /
                 ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))

    # 3) 模板匹配分
    res = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
    _, tmf, _, _ = cv2.minMaxLoc(res)
    return {"hist": round(hist, 3), "ssim": round(ssim, 3), "tm": round(float(tmf), 3)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    # 截图里辣椒的格子（state_after_kill_base.png 第 4 行第 1 列）
    shot = ROOT / "calib" / "state_after_kill_base.png"
    frame = cv2.imread(str(shot))
    if frame is None:
        print(f"缺少截图 {shot}")
        return 2

    # 在图上找红色辣椒：HSV 红色区域
    hsv = cv2.cvtColor(frame[180:700, 80:450], cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 140, 100]), np.array([10, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 140, 100]), np.array([180, 255, 255]))
    mask = cv2.morphologyEx(cv2.bitwise_or(m1, m2), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = [(cv2.contourArea(c), cv2.boundingRect(c)) for c in cnts if cv2.contourArea(c) > 300]
    if not cands:
        print("截图里没找到红色格子")
        return 3
    cands.sort(reverse=True)
    _, (x, y, w, h) = cands[0]
    cx, cy = x + w // 2 + 80, y + h // 2 + 180
    print(f"格子里的辣椒：中心 ({cx},{cy}) 尺寸 {w}×{h}")

    cell = frame[cy - 30:cy + 30, cx - 30:cx + 30]
    cv2.imencode(".png", cell)[1].tofile(str(ROOT / "calib" / "cell_chili.png"))

    man = load_manifest()
    print()
    print("对比 templates/ 里的官方原图：")
    rows = []
    for iid, versions in man.items():
        for q in ("base", "purple", "gold"):
            if q not in versions:
                continue
            tpl = imread_any(ROOT / "templates" / "ingredients" / q / versions[q]["file"])
            if tpl is None:
                continue
            bgr = tpl[:, :, :3] if tpl.shape[2] == 4 else tpl
            r = compare(cell, bgr)
            r["id"], r["q"] = iid, q
            r["sum"] = r["hist"] + r["ssim"] + r["tm"]
            rows.append(r)

    rows.sort(key=lambda d: -d["sum"])
    print(f"  {'食材':14s}{'品质':8s}{'直方图':>8s}{'SSIM':>8s}{'模板分':>8s}")
    for r in rows[:6]:
        print(f"  {r['id']:14s}{r['q']:8s}{r['hist']:>8.3f}{r['ssim']:>8.3f}{r['tm']:>8.3f}")

    # 顺便找 creatures 里的辣椒（蟹虾贝那一套）
    print()
    print("如果上面没有 chili，看看 templates/creatures 里有没有更像的：")
    best = []
    for p in sorted(glob.glob(str(ROOT / "templates" / "creatures" / "*.png")))[:400]:
        tpl = imread_any(p)
        if tpl is None:
            continue
        bgr = tpl[:, :, :3] if tpl.shape[2] == 4 else tpl
        r = compare(cell, bgr)
        best.append((r["hist"] + r["ssim"] + r["tm"], Path(p).stem, r))
    best.sort(reverse=True)
    for s, name, r in best[:5]:
        print(f"  {name:16s} 直方图{r['hist']:.3f} SSIM{r['ssim']:.3f} 模板分{r['tm']:.3f}")

    print()
    print("读法：三项都 >0.85 → 官方原图跟游戏里基本一致，合成数据够用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
