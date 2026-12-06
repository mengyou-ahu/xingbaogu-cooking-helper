"""训练食材图标分类器（28 类，64×64 输入）。

数据：tools/make_train_data.py 合成的 data/train/icons/<食材id>/*.png

产物：
    data/train/icon_cls.onnx     ← 给运行时用
    data/train/icon_classes.json ← 类别顺序（必须和 onnx 输出一一对应）

用法：
    E:\\python\\python.exe tools/train_icon_cls.py
    E:\\python\\python.exe tools/train_icon_cls.py --epochs 40 --per-class-limit 400
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"F:\CookPetit")
DATA = ROOT / "data" / "train" / "icons"
OUT_ONNX = ROOT / "data" / "train" / "icon_cls.onnx"
OUT_CLASSES = ROOT / "data" / "train" / "icon_classes.json"

IMAGE_SIZE = 64


def build_index(limit_per_class: int | None = None):
    classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    samples = []
    for ci, cid in enumerate(classes):
        files = sorted((DATA / cid).glob("*.png"))
        if limit_per_class:
            files = files[:limit_per_class]
        for f in files:
            samples.append((f, ci))
    return classes, samples


class IconDataset:
    """数据集：默认把整批图预载进内存（uint8），每轮省掉十几秒读盘。"""

    def __init__(self, samples, train: bool, preload: bool = True):
        import torch
        self.train = train
        self.preload = preload
        self._cache = None
        if preload:
            arr = np.zeros((len(samples), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
            ys = np.zeros(len(samples), np.int64)
            for i, (path, y) in enumerate(samples):
                img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                arr[i] = cv2.cvtColor(cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB)
                ys[i] = y
            self._cache = (arr, ys)
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import torch
        if self._cache is not None:
            img = self._cache[0][i]
            y = int(self._cache[1][i])
        else:
            path, y = self.samples[i]
            img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        if self.train and random.random() < 0.3:
            dx, dy = random.randint(-2, 2), random.randint(-2, 2)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, M, (IMAGE_SIZE, IMAGE_SIZE),
                                 borderMode=cv2.BORDER_REFLECT)
        x = (img - 0.5) / 0.5
        return torch.from_numpy(x).permute(2, 0, 1).contiguous(), y


def build_model(n_cls: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),                                        # 32
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),                                        # 16
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),                                        # 8
        nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, n_cls),
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0, help="每类最多用多少张，0=全部")
    args = ap.parse_args()

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("还没装 torch。先跑：E:\\python\\python.exe -m pip install torch")
        return 2

    if not DATA.is_dir():
        print(f"缺训练数据 {DATA}，先跑 tools/make_train_data.py")
        return 2

    classes, samples = build_index(args.limit or None)
    if not samples:
        print("训练数据是空的")
        return 2
    random.shuffle(samples)
    split = int(len(samples) * 0.9)
    train_s, val_s = samples[:split], samples[split:]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"类别 {len(classes)}   训练 {len(train_s)}   验证 {len(val_s)}   设备 {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    from torch.utils.data import DataLoader
    tr = DataLoader(IconDataset(train_s, True), batch_size=args.batch, shuffle=True,
                    num_workers=0, drop_last=True)
    va = DataLoader(IconDataset(val_s, False), batch_size=args.batch, shuffle=False,
                    num_workers=0)

    model = build_model(len(classes)).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"参数量 {n_param/1000:.0f}K")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(y)
            correct += int((out.argmax(1) == y).sum())
            tot += len(y)
        sched.step()

        model.eval()
        v_tot, v_correct = 0, 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(device), y.to(device)
                out = model(x)
                v_correct += int((out.argmax(1) == y).sum())
                v_tot += len(y)
        v_acc = v_correct / max(1, v_tot)
        print(f"  ep{ep:02d}  loss {loss_sum/max(1,tot):.3f}  "
              f"train {correct/max(1,tot):.3f}  val {v_acc:.3f}  "
              f"{time.time()-t0:.0f}s")
        if v_acc > best_acc:
            best_acc = v_acc

    # 先存权重（导出失败也不白训）
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    pth = OUT_ONNX.with_suffix(".pth")
    torch.save({"state_dict": model.state_dict(), "classes": classes, "size": IMAGE_SIZE}, pth)
    print(f"  权重已存 {pth}")

    # 导出 onnx
    model.eval().cpu()
    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    try:
        torch.onnx.export(model, dummy, str(OUT_ONNX),
                          input_names=["input"], output_names=["logits"],
                          opset_version=12, do_constant_folding=True)
    except Exception as e:
        print(f"  onnx 导出失败：{e}")
        print("  → 装了 onnxscript 再跑一次即可（权重已经存好）")
        return 3
    OUT_CLASSES.write_text(json.dumps(classes, ensure_ascii=False, indent=1), encoding="utf-8")

    size_mb = OUT_ONNX.stat().st_size / 1024 / 1024
    print()
    print(f"完成：最好验证准确率 {best_acc:.3f}")
    print(f"  {OUT_ONNX}  ({size_mb:.2f} MB)")
    print(f"  {OUT_CLASSES}  ({len(classes)} 类)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
