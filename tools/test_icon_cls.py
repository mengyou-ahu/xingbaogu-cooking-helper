"""用真实游戏截图检验训练出来的分类器，不是看合成数据上的准确率。

做法：拿 calib/ 里几张真实背包截图，逐格跑推理，看预测分布和置信度。
      如果模型只是在合成数据上过拟合，这里会立刻暴露。

用法：
    runtime\\python\\python.exe tools/test_icon_cls.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"F:\CookPetit")
ONNX = ROOT / "data" / "train" / "icon_cls.onnx"
CLASSES = ROOT / "data" / "train" / "icon_classes.json"
SIZE = 64

# ⚠️ 网格**不要**在这里另抄一份。
# 2026-12-07 的教训：这个文件里曾经写死 BAG_X0=142 / STEP_X=75，
# cooking_task 里改了网格它不跟着改，于是"单格验证全对、实跑全错"。
# 现在统一从 cooking_task 里读，改一处、两处都动。
sys.path.insert(0, str(ROOT / "mp"))
from cooking_task import BAG_COLS, BAG_ORIGIN, BAG_ROWS, BAG_STEP  # noqa: E402
from cooking_task import CookingRunner  # noqa: E402

BAG_X0, BAG_Y0 = BAG_ORIGIN
STEP_X, STEP_Y = BAG_STEP
COLS, ROWS = BAG_COLS, BAG_ROWS


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        import onnxruntime as ort
    except ImportError:
        print("缺 onnxruntime")
        return 2
    if not ONNX.is_file():
        print(f"缺模型 {ONNX}")
        return 2

    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    print(f"模型已加载：{len(classes)} 类，输入 {sess.get_inputs()[0].shape}")
    print()

    only = ["cat_615.png", "exp_all.png", "cat_553.png"]
    shots = [ROOT / "calib" / n for n in only if (ROOT / "calib" / n).is_file()]
    for shot in shots:
        frame = cv2.imdecode(np.fromfile(str(shot), np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (720, 1280):
            continue
        print(f"== {shot.name}")
        out_rows = []
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                cx = BAG_X0 + c * STEP_X
                cy = BAG_Y0 + r * STEP_Y
                # 切跟训练一致的 64×64 整格（训练时是整格，含圆底）
                half = 32
                cell = frame[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
                if cell.shape[:2] != (2 * half, 2 * half):
                    row.append("  --  ")
                    continue
                # 空格子必须先判掉：模型对空槽也会给 0.99 的胡话
                if CookingRunner._cell_quality(frame, (cx, cy)) == "empty":
                    row.append("     空")
                    continue
                img = cell
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                rgb = (rgb - 0.5) / 0.5
                x = np.transpose(rgb, (2, 0, 1))[None]
                logits = sess.run(None, {in_name: x})[0][0]
                # softmax
                e = np.exp(logits - logits.max())
                prob = e / e.sum()
                top = int(prob.argmax())
                name = classes[top].split("__")[-1]
                row.append(f"{name:>8s}{prob[top]:>5.2f}")
            out_rows.append(row)
        for i, row in enumerate(out_rows):
            print(f"  行{i}: " + "  ".join(row))
        print()

    print("读法：每格显示 [预测类别 置信度]。")
    print("      置信度普遍很高但结果离谱 → 合成数据和真实画面差太多，要补真实样本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
