"""食材图标分类器（onnx 推理）。

用途：看一眼背包格子就知道里面是什么，不用再点开详情卡问游戏。

模型：data/train/icon_cls.onnx（495 类，64×64 输入，1.16 MB）
类别：data/train/icon_classes.json
    ing__<食材id>        例如 ing__tomato、ing__wheat（同一食材的三种品质已归为一类）
    creatures__<编号>    生物图鉴里的 id，可查 catalog 反推物种与 habitat
    crops__<编号>        作物
    flowers__<slug>      花卉
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class IconClassifier:
    def __init__(self, onnx_path, classes_path, size: int = 64):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.classes: list[str] = json.loads(Path(classes_path).read_text(encoding="utf-8"))
        self.size = size

    @property
    def ready(self) -> bool:
        return bool(self.classes)

    def predict(self, cell_bgr: np.ndarray) -> tuple[str, float]:
        """返回 (类别名, 置信度)。cell_bgr 是格子那一块（任意尺寸，会缩放到 64）。"""
        img = cv2.resize(cell_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        x = np.transpose(rgb, (2, 0, 1))[None]
        logits = self.sess.run(None, {self.input_name: x})[0][0]
        e = np.exp(logits - logits.max())
        prob = e / e.sum()
        idx = int(prob.argmax())
        return self.classes[idx], float(prob[idx])

    def predict_topk(self, cell_bgr: np.ndarray, k: int = 3):
        img = cv2.resize(cell_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        x = np.transpose(rgb, (2, 0, 1))[None]
        logits = self.sess.run(None, {self.input_name: x})[0][0]
        e = np.exp(logits - logits.max())
        prob = e / e.sum()
        order = np.argsort(-prob)[:k]
        return [(self.classes[i], float(prob[i])) for i in order]
