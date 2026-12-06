"""识别层：图标模板匹配 + RapidOCR 文字识别。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TPL_DIR = ROOT / "templates"
LIB_DIR = ROOT / "lib"

if str(LIB_DIR) not in sys.path and LIB_DIR.is_dir():
    sys.path.insert(0, str(LIB_DIR))


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def load_recipe_templates() -> list[tuple[str, str, np.ndarray]]:
    """[(recipe_id, name, image)]"""
    manifest = json.loads((TPL_DIR / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for rid, info in manifest["recipes"].items():
        img = imread_unicode(TPL_DIR / "recipes" / info["file"])
        if img is not None:
            out.append((rid, info.get("name") or rid, img))
    return out


def find_marks(frame: np.ndarray, template: np.ndarray, threshold: float = 0.80,
               scales=(1.0, 0.9, 1.1, 0.8, 1.2, 1.3)) -> list[tuple[int, int, int, int, float]]:
    """多尺度模板匹配 + NMS。返回 [(x, y, w, h, score)]，坐标基于 1280×720 基准。"""
    if frame is None or template is None or template.size == 0:
        return []
    th, tw = template.shape[:2]
    hits = []
    for scale in scales:
        tt = cv2.resize(template, (max(8, int(tw * scale)), max(8, int(th * scale))),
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


def match_icon_in_roi(frame: np.ndarray, roi: tuple[int, int, int, int],
                      templates: list[tuple[str, str, np.ndarray]],
                      threshold: float = 0.62):
    """在 ROI 内识别菜品图标，返回 [(score, rid, name)] 按分数降序。"""
    x, y, w, h = roi
    patch = frame[y:y + h, x:x + w]
    if patch.size == 0:
        return []
    hits = []
    for rid, name, tpl in templates:
        th, tw = tpl.shape[:2]
        for scale in (1.6, 1.45, 1.3, 1.15, 1.0, 0.85, 0.7):
            tt = cv2.resize(tpl, (max(8, int(tw * scale)), max(8, int(th * scale))),
                            interpolation=cv2.INTER_AREA)
            if tt.shape[0] > patch.shape[0] or tt.shape[1] > patch.shape[1]:
                continue
            res = cv2.matchTemplate(patch, tt, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score >= threshold:
                hits.append((float(score), rid, name))
            break
    hits.sort(reverse=True, key=lambda h: h[0])
    return hits


class Ocr:
    """RapidOCR 惰性初始化。"""

    def __init__(self):
        self._engine = None

    @property
    def ready(self) -> bool:
        return self._engine is not None

    def init(self) -> bool:
        if self._engine is not None:
            return True
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
            return True
        except Exception as error:
            print(f"[ocr] 初始化失败：{error}")
            return False

    def read(self, frame: np.ndarray, roi: Optional[tuple[int, int, int, int]] = None,
             min_score: float = 0.5) -> list[dict]:
        """返回 [{'text','score','box'}]，box 为 (x,y,w,h) 基准坐标。"""
        if not self.init():
            return []
        img = frame
        ox = oy = 0
        if roi:
            x, y, w, h = roi
            img = frame[y:y + h, x:x + w]
            ox, oy = x, y
        if img.size == 0:
            return []
        result, _ = self._engine(img)
        out = []
        for box, text, score in (result or []):
            try:
                score = float(score)
            except (TypeError, ValueError):
                continue
            if score < min_score:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append({"text": text, "score": float(score),
                        "box": (int(min(xs)) + ox, int(min(ys)) + oy,
                                int(max(xs) - min(xs)), int(max(ys) - min(ys)))})
        return out
