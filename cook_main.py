"""烹饪助手启动器：用搬进项目的 MaaFramework 运行时跑我们的动作。

运行时（runtime/）来自 MaaPetit（AGPL-3.0），见 runtime/LICENSE.MaaPetit。
"""
from __future__ import annotations

import os
import sys
import time

for _s in (sys.stdout, sys.stderr):
    if _s and hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
# 运行时拷进项目里，独立运行，不依赖外部安装
RT = os.path.join(ROOT, "runtime")
os.environ["MAAFW_BINARY_PATH"] = os.path.join(RT, "maafw")
for p in (os.path.join(RT, "python", "Lib", "site-packages"), ROOT, os.path.join(ROOT, "mp")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ctypes                                       # noqa: E402
from ctypes import wintypes                          # noqa: E402

from maa.controller import Win32Controller          # noqa: E402
from maa.custom_action import CustomAction          # noqa: E402
from maa.define import (MaaWin32InputMethodEnum,    # noqa: E402
                        MaaWin32ScreencapMethodEnum)
from maa.resource import Resource                   # noqa: E402
from maa.tasker import Tasker                       # noqa: E402
from maa.toolkit import Toolkit                     # noqa: E402

TITLE_KEYS = ("星布谷地", "Petit Planet", "Petit")
GAME_HWND: int = 0          # main() 找到窗口后填进来，CustomAction 里用
user32 = ctypes.WinDLL("user32")


def find_window() -> int:
    # 面板「连接设置」里选中的窗口优先（2026-12-06 加）
    want = (os.environ.get("COOK_HWND") or "").strip()
    if want.isdigit():
        hwnd = int(want)
        if user32.IsWindow(hwnd) and user32.IsWindowVisible(hwnd):
            print(f"使用面板选定的窗口 hwnd={hwnd}")
            return hwnd
        print(f"面板选定的窗口 {hwnd} 已失效，重新找")

    hits = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, cls, 128)
        if cls.value in ("UnityWndClass", "UnrealWindow") and any(k in buf.value for k in TITLE_KEYS):
            hits.append(hwnd)
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    if not hits:
        raise SystemExit("找不到《星布谷地》窗口")
    return hits[0]


class Cooking(CustomAction):
    """跑完整烹饪解锁流程。"""

    def run(self, context, argv):
        from daily.runtime import Runtime
        from cooking_task import CookingRunner
        rt = Runtime(context)
        runner = CookingRunner(rt, log=print)
        # 关键：输入不走 Maa 的 Seize（它打不进这个 Unity 窗口），走自己的 SendInput
        runner.attach_input(GAME_HWND)
        # 切到「简单」分类（第一个页签）
        runner.click(100, 50, 1.0)
        done = runner.run(max_recipes=int(os.environ.get("COOK_MAX", "8")))
        print(""); print("解锁完成:", "；".join(done) if done else "（无）")
        return True


class ProbeCats(CustomAction):
    """探测探索界面左侧分类栏：点每个图标，读顶部标题。"""

    def run(self, context, argv):
        from daily.runtime import Runtime
        from cooking_task import CookingRunner, find_marks
        import time as _t
        rt = Runtime(context)
        r = CookingRunner(rt)
        for _ in range(14):
            page = r.page()
            if page == "cook_explore":
                break
            if page == "cook_list":
                tags = find_marks(r.grab(), r.tpl, 0.75)
                if tags:
                    x, y, w, h, _sc = tags[0]
                    r.click(x + w // 2, y + h // 2 - 6, 0.6)
                else:
                    r.scroll(3)
            elif page == "cook_popup":
                r.act_popup()
            else:
                _t.sleep(0.8)
        print("进入探索界面:", r.page())
        for i in range(8):
            yy = 255 + i * 92
            r.click(55, yy, 0.8)
            texts = [h.text for h in rt.ocr(roi=(100, 170, 320, 70)) if h.text]
            print(f"  图标{i + 1} y={yy} -> {texts}")
        return True


class Probe(CustomAction):
    """探针：抓一帧，跑一次 OCR，确认识别链路。"""

    def run(self, context, argv):
        from daily.runtime import Runtime
        rt = Runtime(context)
        frame = rt.capture()
        print("frame:", None if frame is None else frame.shape)
        hits = rt.ocr()
        print("ocr hits:", len(hits))
        for h in hits[:15]:
            print("  ", h.text)
        return True


def main() -> int:
    Toolkit.init_option(ROOT)
    res = Resource()
    job0 = res.post_bundle(os.path.join(RT, "resource"))
    job0.wait()
    print("resource loaded:", job0.succeeded)
    hwnd = find_window()
    global GAME_HWND
    GAME_HWND = hwnd
    # 只激活，不挪动、不改窗口大小（挪动会让点击落空）
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.6)
    # 输入方法选 SendMessage 而不是 Seize：
    # Seize 会在驱动层独占鼠标，连我们自己的 SendInput 都会被它吞掉，
    # 结果就是「探索菜肴」怎么点都没反应。这里只要它的截图和 OCR，
    # 真正的点击由 cooking_task 里的 SendInput 负责。
    ctrl = Win32Controller(hwnd,
                           MaaWin32ScreencapMethodEnum.FramePool,
                           MaaWin32InputMethodEnum.SendMessage,
                           MaaWin32InputMethodEnum.SendMessage)
    ctrl.set_screenshot_target_short_side(720)
    ctrl.post_connection().wait()
    print("controller connected:", ctrl.connected, ctrl.resolution)
    tasker = Tasker()
    print("bind:", tasker.bind(res, ctrl))
    mode = os.environ.get("COOK_MODE", "run")
    if mode == "probe_cats":
        res.register_custom_action("cookpetit.probe_cats", ProbeCats())
        job = tasker.post_task("CookPetit_ProbeCats", {"CookPetit_ProbeCats": {"recognition": "DirectHit", "action": "Custom", "custom_action": "cookpetit.probe_cats"}})
        job.wait()
        return 0
    res.register_custom_action("cookpetit.cooking", Cooking())
    job = tasker.post_task("CookPetit_Cooking", {
        "CookPetit_Cooking": {
            "recognition": "DirectHit",
            "action": "Custom",
            "custom_action": "cookpetit.cooking",
        }
    })
    job.wait()
    print("done:", job.succeeded)
    tasker.post_stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
