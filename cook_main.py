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
        # 任何异常都要打出来：Maa 会把 custom action 里的异常吞掉，
        # 日志里只剩一句 done，看不出去哪儿挂的（2026-12-07 踩过）。
        import traceback
        try:
            return self._run(context, argv)
        except Exception:
            print("!!! 跑挂了，traceback 如下：")
            traceback.print_exc()
            return False

    def _run(self, context, argv):
        from daily.runtime import Runtime
        from cooking_task import CookingRunner
        rt = Runtime(context)
        runner = CookingRunner(rt, log=print)
        # 关键：输入不走 Maa 的 Seize（它打不进这个 Unity 窗口），走自己的 SendInput
        runner.attach_input(GAME_HWND)
        # 从「简单」开始（第一个分类）。以前这里写死 click(100, 50) ——
        # 那是"简单"选中时的槽位坐标，而且等于每次启动都把分类强行拉回简单，
        # 简单做完了也不会往「招牌」「宴客」走。改成按高亮块自己认、自己切。
        from cooking_task import tab_index, tab_highlight, TAB_HL_LEFT
        # 切到「简单」并且**回头确认真的在简单**。
        # 2026-12-07：上次跑完停在宴客页，这次启动时顶部分类条没认出来，
        # switch_tab 就"假设自己已经在简单"返回了成功 —— 一下都没点，
        # 程序却以为站在简单页，整轮白扫。
        runner.switch_tab(1)
        cur = tab_index(runner.grab())
        if cur != 1:
            # 认不出来就按绝对位置硬点「简单」的槽位（100,50 一直都在这个按钮上）
            runner.click(TAB_HL_LEFT[0] + 22, 50, 1.0)
            cur = tab_index(runner.grab())
            print(f"  硬点「简单」后：{cur or '仍认不出'}")
        if cur:
            runner.tab = cur
        print(f"当前分类：{cur or '?'}")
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


class _Tee:
    """同时写面板和控制台的两个出口，再加上一个日志文件。

    面板只显示最后两行，程序一崩就什么都看不见了（2026-12-07 连着两次这么瞎猜）。
    每次跑都留一份完整日志在 logs/run_*.log，出问题能直接翻。
    """

    def __init__(self, *streams):
        self.streams = streams

    def write(self, x):
        for st in self.streams:
            try:
                st.write(x)
                st.flush()          # 立刻落盘：不然程序没退出前日志文件一直是空的
            except Exception:
                pass
        return len(x)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def _setup_log() -> None:
    import time as _t
    d = os.path.join(ROOT, "logs")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, _t.strftime("run_%Y%m%d_%H%M%S.log"))
    f = open(path, "w", encoding="utf-8", errors="replace")
    orig = sys.stdout
    sys.stdout = _Tee(orig, f)
    sys.stderr = sys.stdout
    print(f"[日志] {path}")


def main() -> int:
    _setup_log()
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
