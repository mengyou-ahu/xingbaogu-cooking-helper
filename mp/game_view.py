"""Shared capture geometry for game recognition and input coordinates.

修改自 MaaPetit（https://github.com/architect9331/MaaPetit，AGPL-3.0-only）：
新增 FRAME_TOLERANCE = 4 —— 原版只认 1280×720，客户区 1920×1081 缩到短边
得 1279×720，为这一像素把整条流程拦在门口不值得。
"""
from __future__ import annotations

from navigation.models import NavigationError


class GameFrameSizeError(NavigationError):
    pass


ALLOWED_FRAME_SIZES: set[tuple[int, int]] = {(1280, 720)}
# 实测会差一两个像素：客户区 1920×1081 缩到短边 720 就是 1279×720。
# 为这一像素把整条流程拦在门口不值得，容差内放行（坐标误差 <0.1%，可忽略）。
FRAME_TOLERANCE = 4


def require_game_frame(frame):
    if frame is None or frame.size == 0:
        raise NavigationError("未获取到游戏画面。")
    height, width = frame.shape[:2]
    if (width, height) in ALLOWED_FRAME_SIZES:
        return
    if abs(width - 1280) <= FRAME_TOLERANCE and abs(height - 720) <= FRAME_TOLERANCE:
        return
    ratio_hint = "（检测到 16:10 屏幕/窗口）" if width == 1152 and height == 720 else ""
    raise GameFrameSizeError(
        f"当前游戏截图为 {width}×{height}{ratio_hint}，识别与点击需要 1280×720 基准画面。"
        "请在游戏设置中切换为 16:9 窗口分辨率（推荐 1920×1080 或 1280×720），"
        "不要最大化拉伸为 16:10，确认窗口保持 16:9 后重新运行。")
