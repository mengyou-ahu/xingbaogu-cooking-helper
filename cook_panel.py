"""星布谷地 · 烹饪助手 —— 控制面板（customtkinter / Fluent 风格）

用 E:\\python\\python.exe 跑，实际执行交给 runtime python 子进程：
暂停 = 标志文件，停止 = 结束子进程，两件事互不干扰。

    E:\\python\\python.exe cook_panel.py      或双击「启动烹饪助手.bat」

F9 = 暂停/继续（全局热键，游戏在前台也管用）
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import subprocess
import threading
import tkinter as tk
from ctypes import wintypes

import customtkinter as ctk

if getattr(sys, "frozen", False):
    # PyInstaller 打包后：以 exe 所在目录为根，别人解压到哪都能跑
    ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    # 直接跑源码：以本文件所在目录为根
    ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, "runtime", "python", "python.exe")
SCRIPT = os.path.join(ROOT, "cook_main.py")
PAUSE_FLAG = os.path.join(ROOT, "runtime", "pause.flag")
TOTAL_DISHES = 44

SETTINGS = os.path.join(ROOT, "settings.json")


def load_settings() -> dict:
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(d: dict) -> None:
    try:
        with open(SETTINGS, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


GAME_TITLE_KEYS = ("星布谷地", "Petit Planet", "Petit")
GAME_CLASSES = ("UnityWndClass", "UnrealWindow")

HELP_TEXT = """【它替你做什么】

  自己找烹饪列表里没掌握的菜，认菜名 → 切厨具 → 放料 → 点开始，
  做完一道接下一道，全自动。一轮默认最多做 8 道。


【三步上手】

  1. 关掉 MaaPetit 客户端
     （它独占鼠标输入，会把这里的点击吞掉）

  2. 打开游戏，切到「烹饪列表」页
     窗口别挪、别改大小 —— 改了就全对不上

  3. 面板点「开始」


【随时喊停】

  F9       暂停 / 继续（游戏在前台也管用，暂停后完全不碰鼠标键盘）
  「停止」  直接结束子进程，不会留一地材料


【开关说明】

  「允许使用高级食材（紫/金）」
     关：只用基础品质，缺材料就换下一道（推荐，不烧紫金）
     开：缺基础品质时，允许拿紫色的凑


【它不干什么】

  · 不聊天、不代替你玩别的（种植、捕鱼、采集都不碰）
  · 不改游戏文件、不读内存、不注入
  · 它只做两件事：看屏幕 + 发鼠标点击
  · 识别全在本机跑，不联网


【卡住了怎么办】

  · 点了没反应        → 是不是 MaaPetit 还开着
  · 所有坐标都点错    → 游戏窗口被挪过 / 改过大小
  · 日志「[跳过] OCR」→ 那道菜不在配方库里（现在 148 道）
  · 厨具点错          → 面板格子变了，日志会有「走兜底坐标」


【小知识】

  数据：148 道菜的厨具、槽位、品质要求，都写在 data/原始_catalog.json
  识别：495 类图标分类器 + 简体中文 OCR
  点击：自己的 SendInput（没用 Maa 的独占模式，那个打不进这游戏）
"""


def list_windows() -> list[dict]:
    """枚举能接的窗口：游戏排最前，其余按标题。给「连接设置」用。"""
    user32 = ctypes.WinDLL("user32")
    out: list[dict] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        try:
            return _cb(hwnd) or True
        except Exception:
            return True          # 某一个窗口读不出来，别让整个枚举中断

    def _cb(hwnd):
        if not user32.IsWindowVisible(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        title = (buf.value or "").strip()
        if not title:
            return True
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        # 显示客户区（游戏画面）而不是整窗外框：外框把标题栏和边框算进去了，
        # 会冒出 1938×1127 这种非 16:9 的数，看着像助手挑毛病（2026-12-06 老大问过）
        cr = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(cr))
        cw, ch = cr.right - cr.left, cr.bottom - cr.top
        if cw < 640 or ch < 360:
            return True
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, cls, 128)
        is_game = cls.value in GAME_CLASSES and any(k in title for k in GAME_TITLE_KEYS)
        out.append({"hwnd": hwnd, "title": title, "cls": cls.value,
                    "w": cw, "h": ch, "win_w": r.right - r.left,
                    "win_h": r.bottom - r.top, "game": is_game})
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    out.sort(key=lambda x: (0 if x["game"] else 1, x["title"]))
    return out

# ── 配色（白底黑字 · 2026-12-05 老大定的）──────────
BG = "#eef1f3"          # 页面底
SIDEBAR = "#ffffff"     # 左栏
CARD = "#ffffff"        # 卡片
CARD_HI = "#f7f9fa"
TEXT = "#1f2328"        # 正文黑字
TEXT_DIM = "#6b7280"    # 次要灰字
ACCENT = "#2ea88a"      # 青绿主色
ACCENT_HI = "#37c3a1"
WARN = "#e0a13a"
DANGER = "#d9534f"
OK = "#12a150"
BORDER = "#e4e8eb"

BTN_START_BG = "#b9e8db"    # 浅青绿底
BTN_START_FG = "#0d4a3c"
BTN_PAUSE_BG = "#fbe0ab"    # 浅琥珀底
BTN_PAUSE_FG = "#5a3d08"
BTN_STOP_BG = "#f6c0be"     # 浅红底
BTN_STOP_FG = "#6b1a18"
BTN_GO_BG = "#b6ebc9"       # 继续（绿）
BTN_GO_FG = "#0b4a25"


class Panel:
    def __init__(self):
        ctk.set_appearance_mode("light")
        self.root = ctk.CTk()
        self.root.title("星布谷地 · 烹饪助手")
        self.root.geometry("820x720+280+90")    # 固定位置，避免跑到屏幕外看不见
        self.root.configure(fg_color=BG)
        self.settings = load_settings()
        self.pin = bool(self.settings.get("pinned", False))   # 老大要能自己关掉「一直最前」
        self.root.attributes("-topmost", self.pin)
        self.root.minsize(760, 660)

        self.proc: subprocess.Popen | None = None
        self.paused = False
        self.done_count = 0
        self.state = "idle"
        self._wins: list[dict] = []
        self._sel_hwnd = 0

        self._build()
        self._clear_pause()
        self._start_hotkey()
        self._refresh_windows()
        self._refresh()

    # ── 界面 ─────────────────────────────────────────
    def _build(self):
        # 顶部栏
        top = ctk.CTkFrame(self.root, fg_color=SIDEBAR, corner_radius=0, height=64,
                           border_width=0)
        top.pack(fill="x")
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="◆", font=("Segoe UI", 20, "bold"),
                     text_color=ACCENT).pack(side="left", padx=(20, 10))
        ctk.CTkLabel(top, text="星布谷地 · 烹饪助手",
                     font=("Microsoft YaHei UI", 17, "bold"),
                     text_color=TEXT).pack(side="left")
        self.lbl_state = ctk.CTkLabel(top, text="● 待机",
                                      font=("Microsoft YaHei UI", 12, "bold"),
                                      text_color=TEXT_DIM)
        self.lbl_state.pack(side="right", padx=20)
        self.b_pin = ctk.CTkButton(
            top, text="置顶", width=64, height=28, corner_radius=8,
            font=("Microsoft YaHei UI", 10, "bold"),
            fg_color=CARD_HI, hover_color="#e4e8eb", text_color=TEXT,
            border_width=1, border_color=BORDER, command=self._toggle_pin)
        self.b_pin.pack(side="right", padx=(0, 8))

        body = ctk.CTkFrame(self.root, fg_color=BG, corner_radius=0)
        body.pack(fill="both", expand=True, padx=14, pady=14)

        # ── 左栏：控制 ──────────────────────────────
        left = ctk.CTkFrame(body, fg_color=SIDEBAR, corner_radius=14, width=190,
                            border_width=1, border_color=BORDER)
        left.pack(side="left", fill="y", padx=(0, 14))
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="控 制", font=("Microsoft YaHei UI", 11, "bold"),
                     text_color=TEXT_DIM).pack(anchor="w", padx=18, pady=(18, 8))

        # 一句话说明（2026-12-06 老大要的）
        ctk.CTkLabel(left, text="① 打开游戏，切到烹饪界面\n② 再点下面的「开始」",
                     font=("Microsoft YaHei UI", 9), text_color=TEXT_DIM,
                     justify="left").pack(anchor="w", padx=18, pady=(0, 10))

        self.b_start = ctk.CTkButton(
            left, text="开始", height=46, corner_radius=10,
            font=("Microsoft YaHei UI", 13, "bold"),
            fg_color=BTN_START_BG, hover_color="#a3ded0", text_color=BTN_START_FG,
            text_color_disabled="#7c8a86",
            command=self.start)
        self.b_start.pack(fill="x", padx=14, pady=4)

        self.b_pause = ctk.CTkButton(
            left, text="暂停  F9", height=46, corner_radius=10,
            font=("Microsoft YaHei UI", 13, "bold"),
            fg_color=BTN_PAUSE_BG, hover_color="#f5d190", text_color=BTN_PAUSE_FG,
            text_color_disabled="#8a7d62",
            command=self.toggle_pause)
        self.b_pause.pack(fill="x", padx=14, pady=4)

        self.b_stop = ctk.CTkButton(
            left, text="停止", height=46, corner_radius=10,
            font=("Microsoft YaHei UI", 13, "bold"),
            fg_color=BTN_STOP_BG, hover_color="#f0aba8", text_color=BTN_STOP_FG,
            text_color_disabled="#96706c",
            command=self.stop)
        self.b_stop.pack(fill="x", padx=14, pady=4)

        ctk.CTkLabel(left, text="F9 随时暂停\n暂停后完全不碰鼠标",
                     font=("Microsoft YaHei UI", 9), text_color=TEXT_DIM,
                     justify="left").pack(anchor="w", padx=18, pady=(10, 0))

        # 这个辅助干什么（老大 2026-12-06 要的：怕别人不会用）
        info = ctk.CTkFrame(left, fg_color=CARD_HI, corner_radius=10,
                            border_width=1, border_color=BORDER)
        info.pack(fill="x", padx=12, pady=(14, 0))
        ctk.CTkLabel(info, text="这个辅助干什么", font=("Microsoft YaHei UI", 10, "bold"),
                     text_color=TEXT, anchor="w").pack(fill="x", padx=10, pady=(10, 4))
        ctk.CTkLabel(info, text="自己找没掌握的菜，切厨具、\n放料、点开始，做完一道接下一道。",
                     font=("Microsoft YaHei UI", 9), text_color=TEXT_DIM,
                     justify="left", anchor="w", wraplength=152).pack(fill="x", padx=10)
        ctk.CTkButton(info, text="使用说明", height=28, corner_radius=8,
                      font=("Microsoft YaHei UI", 10, "bold"),
                      fg_color=SIDEBAR, hover_color="#e7ebee", text_color=TEXT,
                      border_width=1, border_color=BORDER,
                      command=self._show_help).pack(fill="x", padx=10, pady=(8, 10))

        # ── 右栏 ────────────────────────────────────
        right = ctk.CTkFrame(body, fg_color=BG, corner_radius=0)
        right.pack(side="left", fill="both", expand=True)

        # ── 连接设置卡（学杏鲍菇助手那套：选窗口 + 刷新 + 资源）──
        conn = ctk.CTkFrame(right, fg_color=CARD, corner_radius=14, border_width=1,
                            border_color=BORDER)
        conn.pack(fill="x", pady=(0, 12))

        chead = ctk.CTkFrame(conn, fg_color="transparent")
        chead.pack(fill="x", padx=20, pady=(14, 8))
        ctk.CTkLabel(chead, text="连接设置", font=("Microsoft YaHei UI", 13, "bold"),
                     text_color=TEXT).pack(side="left")
        self.lbl_link = ctk.CTkLabel(chead, text="● 未找到游戏",
                                     font=("Microsoft YaHei UI", 11, "bold"),
                                     text_color="#c0392b")
        self.lbl_link.pack(side="right")

        wrow = ctk.CTkFrame(conn, fg_color="transparent")
        wrow.pack(fill="x", padx=20, pady=(0, 8))
        self.win_menu = ctk.CTkOptionMenu(
            wrow, values=["（没找到窗口）"], height=34, corner_radius=8,
            font=("Microsoft YaHei UI", 12),
            fg_color=CARD_HI, text_color=TEXT,
            button_color="#e4e8eb", button_hover_color="#d3d9de",
            dropdown_fg_color=CARD, dropdown_text_color=TEXT,
            dropdown_hover_color=CARD_HI,
            command=self._on_pick_window)
        self.win_menu.pack(side="left", fill="x", expand=True)
        self.b_refresh = ctk.CTkButton(
            wrow, text="⟳", width=42, height=34, corner_radius=8,
            font=("Microsoft YaHei UI", 14, "bold"),
            fg_color=CARD_HI, hover_color="#dfe4e8", text_color=TEXT,
            command=self._refresh_windows)
        self.b_refresh.pack(side="left", padx=(8, 0))

        rrow = ctk.CTkFrame(conn, fg_color="transparent")
        rrow.pack(fill="x", padx=20, pady=(0, 16))
        self.res_menu = ctk.CTkOptionMenu(
            rrow, values=["默认资源（简体中文 16:9）"], height=34, corner_radius=8,
            font=("Microsoft YaHei UI", 12),
            fg_color=CARD_HI, text_color=TEXT,
            button_color="#e4e8eb", button_hover_color="#d3d9de",
            dropdown_fg_color=CARD, dropdown_text_color=TEXT,
            dropdown_hover_color=CARD_HI)
        self.res_menu.pack(side="left", fill="x", expand=True)
        self.res_menu.set("默认资源（简体中文 16:9）")

        # 状态卡
        card = ctk.CTkFrame(right, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        card.pack(fill="x")

        self.lbl_cur = ctk.CTkLabel(card, text="当前：—",
                                    font=("Microsoft YaHei UI", 15, "bold"),
                                    text_color=TEXT, anchor="w")
        self.lbl_cur.pack(fill="x", padx=20, pady=(16, 2))

        self.lbl_sub = ctk.CTkLabel(card, text="本次已做 0 道",
                                    font=("Microsoft YaHei UI", 11),
                                    text_color=TEXT_DIM, anchor="w")
        self.lbl_sub.pack(fill="x", padx=20)

        self.bar = ctk.CTkProgressBar(card, height=8, corner_radius=4,
                                      fg_color="#e4e8eb", progress_color=ACCENT)
        self.bar.pack(fill="x", padx=20, pady=(10, 16))
        self.bar.set(0)

        # 选项卡（照 BetterGI 那种开关行的样式）
        qcard = ctk.CTkFrame(right, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        qcard.pack(fill="x", pady=(12, 0))
        ctk.CTkLabel(qcard, text="选项", font=("Microsoft YaHei UI", 11, "bold"),
                     text_color=TEXT_DIM).pack(anchor="w", padx=20, pady=(14, 6))

        # 紫、金分两个开关（老大 2026-12-07 要的）
        # 配方自己硬要求某品质时（148 道里 93 道有），这里管不着 —— 该用还是用，
        # 不然那些菜永远做不出来。这两个开关只管"没写要求时能不能拿高级的凑"。
        self.allow_purple = tk.BooleanVar(value=False)
        self.row_purple, self.sw_purple = self._toggle_row(
            qcard,
            "允许用紫色食材",
            "关着：没写品质要求的菜只拿基础材料；开着：缺基础时允许拿紫色凑",
            self.allow_purple,
            self._on_quality)
        self.row_purple.pack(fill="x", padx=16, pady=(2, 6))

        self.allow_gold = tk.BooleanVar(value=False)
        self.row_gold, self.sw_gold = self._toggle_row(
            qcard,
            "允许用金色食材",
            "关着：金色的不碰；开着：缺基础/紫色时允许拿金色凑（更烧料）",
            self.allow_gold,
            self._on_quality)
        self.row_gold.pack(fill="x", padx=16, pady=(0, 14))

        # 日志卡
        lcard = ctk.CTkFrame(right, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        lcard.pack(fill="both", expand=True, pady=(12, 0))
        ctk.CTkLabel(lcard, text="跑批记录", font=("Microsoft YaHei UI", 11, "bold"),
                     text_color=TEXT_DIM).pack(anchor="w", padx=20, pady=(12, 4))
        self.log = ctk.CTkTextbox(lcard, corner_radius=10, fg_color="#f7f9fa",
                                  text_color=TEXT, font=("Consolas", 10),
                                  wrap="word", border_width=1, border_color=BORDER)
        self.log.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.log.configure(state="disabled")

    # ── 开关行（学 BetterGI 的 ToggleSwitch 卡片）──────
    def _toggle_row(self, parent, title: str, desc: str, var, command):
        row = ctk.CTkFrame(parent, fg_color=CARD_HI, corner_radius=10,
                           border_width=1, border_color=BORDER)
        tv = ctk.CTkFrame(row, fg_color="transparent")
        tv.pack(side="left", fill="both", expand=True, padx=(14, 6), pady=9)
        ctk.CTkLabel(tv, text=title, font=("Microsoft YaHei UI", 12),
                     text_color=TEXT, anchor="w").pack(fill="x")
        ctk.CTkLabel(tv, text=desc, font=("Microsoft YaHei UI", 9),
                     text_color=TEXT_DIM, anchor="w",
                     justify="left", wraplength=420).pack(fill="x")
        sw = ctk.CTkSwitch(row, text="", variable=var, width=46, height=22,
                           switch_width=46, switch_height=22,
                           progress_color=ACCENT, fg_color="#d5dadf",
                           button_color="#ffffff", button_hover_color="#f2f5f7",
                           command=command)
        sw.pack(side="right", padx=(6, 16))
        return row, sw

    def _on_quality(self):
        for row, var in ((self.row_purple, self.allow_purple),
                         (self.row_gold, self.allow_gold)):
            on = var.get()
            row.configure(fg_color="#e8f7f2" if on else CARD_HI,
                          border_color="#9fdcce" if on else BORDER)

    # ── 置顶开关 ─────────────────────────────────────
    def _apply_pin(self):
        """跑批时一律不置顶（别压游戏）；待机时按用户选择。"""
        running = self.proc is not None and self.proc.poll() is None
        on = self.pin and not running
        try:
            self.root.attributes("-topmost", on)
        except Exception:
            pass
        if hasattr(self, "b_pin"):
            self.b_pin.configure(
                text="置顶中" if self.pin else "已取消置顶",
                fg_color=ACCENT if self.pin else CARD_HI,
                text_color="#ffffff" if self.pin else TEXT,
                hover_color=ACCENT_HI if self.pin else "#e4e8eb")

    def _toggle_pin(self):
        self.pin = not self.pin
        self.settings["pinned"] = self.pin
        save_settings(self.settings)
        self._apply_pin()
        self._append("面板已" + ("置顶（会一直压在最前面）" if self.pin else "取消置顶（点 QQ 就盖住它了）"))

    # ── 使用说明 ─────────────────────────────────────
    def _show_help(self):
        win = ctk.CTkToplevel(self.root)
        win.title("使用说明 · 星布谷地烹饪助手")
        win.geometry("600x640")
        win.configure(fg_color=BG)
        win.transient(self.root)
        win.attributes("-topmost", True)

        ctk.CTkLabel(win, text="星布谷地 · 烹饪助手 —— 使用说明",
                     font=("Microsoft YaHei UI", 14, "bold"),
                     text_color=TEXT).pack(anchor="w", padx=20, pady=(16, 8))

        box = ctk.CTkTextbox(win, corner_radius=10, fg_color=CARD, text_color=TEXT,
                             font=("Microsoft YaHei UI", 11), wrap="word",
                             border_width=1, border_color=BORDER)
        box.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        box.insert("1.0", HELP_TEXT)
        box.see("1.0")          # 打开时停在开头，别一上来就滚到底
        box.configure(state="disabled")

        ctk.CTkButton(win, text="知道了", height=36, corner_radius=8,
                      font=("Microsoft YaHei UI", 12, "bold"),
                      fg_color=ACCENT, hover_color=ACCENT_HI, text_color="#ffffff",
                      command=win.destroy).pack(pady=(0, 16))

    # ── 连接设置 ─────────────────────────────────────
    def _label_of(self, w: dict) -> str:
        return f'{w["title"]}   {w["w"]}×{w["h"]}'

    def _refresh_windows(self):
        self._wins = list_windows()
        labels = [self._label_of(w) for w in self._wins] or ["（没找到窗口）"]
        self.win_menu.configure(values=labels)
        idx = next((i for i, w in enumerate(self._wins) if w["game"]), 0)
        self.win_menu.set(labels[idx])
        self._sel_hwnd = self._wins[idx]["hwnd"] if self._wins else 0
        self._update_link()

    def _on_pick_window(self, choice: str):
        for w in self._wins:
            if self._label_of(w) == choice:
                self._sel_hwnd = w["hwnd"]
                break
        self._update_link()

    def _update_link(self):
        win = next((w for w in self._wins if w["hwnd"] == self._sel_hwnd), None)
        if win is None:
            self.lbl_link.configure(text="● 未找到游戏", text_color="#c0392b")
        elif win["game"]:
            self.lbl_link.configure(text=f'● {win["title"]}', text_color="#0f8f45")
        else:
            self.lbl_link.configure(text="● 选中的不是游戏窗口", text_color="#a9701c")

    # ── 状态 ─────────────────────────────────────────
    def _refresh(self):
        running = self.proc is not None and self.proc.poll() is None
        label, color = {
            "idle": ("● 待机", TEXT_DIM),
            "running": ("● 运行中", "#0f8f45"),
            "paused": ("‖ 已暂停", "#a9701c"),
        }.get(self.state, ("● 待机", TEXT_DIM))
        self.lbl_state.configure(text=label, text_color=color)

        self.b_start.configure(state="disabled" if running else "normal")
        self.b_pause.configure(state="normal" if running else "disabled",
                               text="继续  F9" if self.paused else "暂停  F9",
                               fg_color=BTN_GO_BG if self.paused else BTN_PAUSE_BG,
                               text_color=BTN_GO_FG if self.paused else BTN_PAUSE_FG)
        self.b_stop.configure(state="normal" if running else "disabled")

    def _set_state(self, st: str):
        self.state = st
        self._refresh()

    def _append(self, line: str):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def log_line(self, line: str):
        self.root.after(0, self._append, line)

    # ── 暂停 ─────────────────────────────────────────
    def _set_pause(self):
        os.makedirs(os.path.dirname(PAUSE_FLAG), exist_ok=True)
        with open(PAUSE_FLAG, "w", encoding="utf-8") as f:
            f.write("paused")

    def _clear_pause(self):
        try:
            os.remove(PAUSE_FLAG)
        except OSError:
            pass

    def toggle_pause(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        self.paused = not self.paused
        if self.paused:
            self._set_pause()
            self._set_state("paused")
            self._append("‖ 已暂停 —— 鼠标键盘都归老大，本鱼不碰")
        else:
            self._clear_pause()
            self._set_state("running")
            self._append("▶ 继续跑")

    # ── 开始 / 停止 ──────────────────────────────────
    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self._clear_pause()
        self.paused = False
        self.done_count = 0
        self.bar.set(0)
        self.lbl_sub.configure(text="本次已做 0 道")
        self.lbl_cur.configure(text="当前：启动中…")
        env = os.environ.copy()
        env["COOK_ALLOW_PURPLE"] = "1" if self.allow_purple.get() else "0"
        env["COOK_ALLOW_GOLD"] = "1" if self.allow_gold.get() else "0"
        env.pop("COOK_QUALITY", None)
        env["PYTHONIOENCODING"] = "utf-8"
        if self._sel_hwnd:
            env["COOK_HWND"] = str(self._sel_hwnd)   # 连接设置里选的那个窗口
        try:
            self.proc = subprocess.Popen(
                [PY, "-u", SCRIPT], cwd=ROOT,     # -u：关掉缓冲，日志才能实时看到
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env,
                creationflags=subprocess.CREATE_NO_WINDOW)
        except Exception as e:
            self._append(f"启动失败：{e}")
            self._set_state("idle")
            return
        self._set_state("running")
        # 关键：跑的时候不能置顶，否则会把游戏压回后面
        self._apply_pin()
        qs = ["基础"]
        if self.allow_purple.get():
            qs.append("紫")
        if self.allow_gold.get():
            qs.append("金")
        self._append(f"开始跑（允许品质：{' / '.join(qs)}；配方强制要求的另算）")
        self._append("（面板已取消置顶，游戏会到前面来）")
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            self.log_line(line)
            self.root.after(0, self._on_line, line)
        proc.wait()
        self.root.after(0, self._on_exit, proc.returncode)

    def _on_line(self, line: str):
        if "[popup]" in line and "探索菜肴" in line:
            name = line.split("[popup]")[-1].strip().split("（")[0].strip()
            if name:
                self.lbl_cur.configure(text=f"当前：{name}")
        elif "✅" in line:
            self.done_count += 1
            name = line.split("✅")[-1].strip()
            self.lbl_cur.configure(text=f"当前：{name} ✅")
            self.lbl_sub.configure(text=f"本次已做 {self.done_count} 道")
            self.bar.set(min(1.0, self.done_count / max(1, TOTAL_DISHES)))
        elif "解锁完成" in line:
            self.lbl_cur.configure(text="当前：—")

    def _on_exit(self, code):
        self._clear_pause()
        self.paused = False
        self.proc = None
        try:
            self.root.deiconify()
            self._apply_pin()              # 停了按用户的选择恢复置顶
        except Exception:
            pass
        self._set_state("idle")
        self._append(f"—— 结束（退出码 {code}），本次做出 {self.done_count} 道 ——")

    def stop(self):
        self._apply_pin()
        if self.proc is not None and self.proc.poll() is None:
            self._append("正在停止…")
            self._clear_pause()
            self.paused = False
            try:
                self.proc.terminate()
            except Exception:
                pass
        self._set_state("idle")

    # ── F9 全局热键 ──────────────────────────────────
    def _start_hotkey(self):
        threading.Thread(target=self._hotkey_loop, daemon=True).start()

    def _hotkey_loop(self):
        user32 = ctypes.WinDLL("user32")
        MOD_NOREPEAT = 0x4000
        VK_F9 = 0x78
        if not user32.RegisterHotKey(None, 1, MOD_NOREPEAT, VK_F9):
            self.log_line("⚠ F9 注册失败（可能被别的程序占了），用面板上的按钮")
            return
        self.log_line("✓ F9 已就绪 —— 随时能喊停")
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == 0x0312:
                self.root.after(0, self.toggle_pause)
        user32.UnregisterHotKey(None, 1)


def main() -> int:
    panel = Panel()
    root = panel.root

    def on_close():
        if panel.proc is not None and panel.proc.poll() is None:
            panel.proc.terminate()
        panel._clear_pause()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
