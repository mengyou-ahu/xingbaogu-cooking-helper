"""生成 exe 图标（多尺寸 .ico）。

用游戏里的菜品图标当底，加一圈青绿圆底，做出一个像样的应用图标。

用法：
    E:\\python\\python.exe tools/make_icon.py
输出：
    F:\\CookPetit\\app.ico   （16/32/48/64/128/256 六种尺寸）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(r"F:\CookPetit")
OUT = ROOT / "app.ico"

# 候选菜品图（带 alpha，圆盘造型，适合做图标）
CANDIDATES = [
    "templates/recipes/2010032_GameplayEntity_Cook_xinyiluosongtang_s.png",  # 番茄龙虾汤
    "templates/recipes/2010042_GameplayEntity_Cook_haixiantang_s.png",       # 海鲜粥
    "templates/recipes/2010030_GameplayEntity_Cook_yunpianzhou_s.png",       # 谷物粥
]

BG_TOP = (61, 191, 166)      # 青绿
BG_BOTTOM = (26, 122, 110)   # 深青


def round_rect_bg(size: int) -> Image.Image:
    """圆角方形渐变底（Windows 图标习惯）。"""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    for y in range(size):
        t = y / max(1, size - 1)
        c = tuple(int(BG_TOP[i] * (1 - t) + BG_BOTTOM[i] * t) for i in range(3))
        ImageDraw.Draw(grad).line([(0, y), (size, y)], fill=c + (255,))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=255)
    img = Image.composite(grad, img, mask)
    return img


def build(size: int) -> Image.Image:
    base = round_rect_bg(size)

    # 菜品图：取第一张能读到的
    icon = None
    for rel in CANDIDATES:
        p = ROOT / rel
        if p.is_file():
            icon = Image.open(p).convert("RGBA")
            break
    if icon is None:
        return base

    # 菜品放中间，占 72%
    target = int(size * 0.72)
    w, h = icon.size
    scale = min(target / w, target / h)
    icon = icon.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)

    # 一点点阴影，让它浮起来
    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sx = (size - icon.width) // 2
    sy = (size - icon.height) // 2 + max(1, size // 32)
    sh = Image.new("RGBA", icon.size, (0, 0, 0, 90))
    shadow.paste(sh, (sx, sy), icon)
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(1, size // 48)))
    base.alpha_composite(shadow)

    base.alpha_composite(icon, ((size - icon.width) // 2, (size - icon.height) // 2))
    return base


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sizes = [16, 32, 48, 64, 128, 256]
    imgs = [build(s) for s in sizes]

    # PIL 的 ico 保存会自己缩放出多个尺寸
    imgs[-1].save(OUT, format="ICO",
                  sizes=[(s, s) for s in sizes])
    print(f"已生成 {OUT}  ({OUT.stat().st_size/1024:.1f} KB)")
    print(f"  尺寸: {sizes}")

    # 顺便存一张预览大图，方便肉眼确认
    prev = ROOT / "calib" / "app_icon_preview.png"
    prev.parent.mkdir(exist_ok=True)
    imgs[-1].save(prev)
    print(f"  预览: {prev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
