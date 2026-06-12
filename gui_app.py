"""
GUI Application — tkinter-based interface for the surveillance system.

Provides:
- Live camera feed display (centred)
- Monitoring start / stop controls
- Stranger alert overlay ("你是谁")
- Face enrollment dialog with live preview
- Face management dialog (list, view, delete by selection or name)
- Status bar
- Window centring on startup
"""

import os
import queue
import sys
import threading
import time
from datetime import datetime
from tkinter import (
    Tk, Toplevel, Frame, Canvas, Label, Button, Entry, Listbox,
    Scrollbar, messagebox, StringVar, simpledialog,
    BOTH, LEFT, RIGHT, TOP, BOTTOM, X, Y, YES, NO,
    HORIZONTAL, VERTICAL, SINGLE, MULTIPLE, END, DISABLED, NORMAL,
    FLAT, SUNKEN, RAISED,
)
from tkinter import ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw

from config import (
    WINDOW_TITLE, WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT,
    APP_BG_COLOR, APP_FG_COLOR, APP_ACCENT_COLOR,
    APP_WARNING_COLOR, APP_INFO_COLOR, APP_THEME_COLOR,
    DISPLAY_WIDTH, ICON_FILE, ICON_PNG, IS_WINDOWS,
    RECORDINGS_DIR,
)
from face_manager import FaceManager
from monitor_engine import MonitorEngine

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CARD_BG = "#2d2d44"
CARD_FG = "#e0e0e0"
BTN_BG = "#3d3d58"
BTN_HOVER = "#4d4d6e"
BTN_ACTIVE = "#5d5d7e"
DANGER_BG = "#8b0000"
DANGER_HOVER = "#a00000"
SUCCESS_BG = "#006b4a"


# ======================================================================
# Helper: generate the camera icon at runtime
# ======================================================================

def _draw_rounded_rect(draw: ImageDraw.Draw, xy: list, radius: int,
                       fill: tuple) -> None:
    """Fallback rounded-rectangle for Pillow < 9.2."""
    if hasattr(draw, "rounded_rectangle"):
        draw.rounded_rectangle(xy, radius=radius, fill=fill)
        return
    # Manual fallback — draw four corner circles + two rectangles
    x1, y1, x2, y2 = xy
    r = radius
    draw.rectangle([x1 + r, y1, x2 - r, y2], fill=fill)
    draw.rectangle([x1, y1 + r, x2, y2 - r], fill=fill)
    draw.pieslice([x1, y1, x1 + 2 * r, y1 + 2 * r], 180, 270, fill=fill)
    draw.pieslice([x2 - 2 * r, y1, x2, y1 + 2 * r], 270, 360, fill=fill)
    draw.pieslice([x1, y2 - 2 * r, x1 + 2 * r, y2], 90, 180, fill=fill)
    draw.pieslice([x2 - 2 * r, y2 - 2 * r, x2, y2], 0, 90, fill=fill)


def generate_camera_icon(size: int = 256) -> Image.Image:
    """Draw a surveillance-camera icon on a transparent background."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    m = size * 0.12                     # margin
    bt = size * 0.22                    # body-top
    bb = size * 0.72                    # body-bottom
    bl, br = m, size - m                # body-left/right

    # ---- body ----
    _draw_rounded_rect(d,
        [bl, bt, br, bb],
        radius=int(size * 0.10),
        fill=(55, 55, 60, 255),
    )

    # ---- lens outer ----
    cx, cy = size / 2, size / 2
    lr = size * 0.175
    d.ellipse(
        [cx - lr, cy - lr, cx + lr, cy + lr],
        fill=(25, 25, 30, 255),
    )
    # lens inner ring
    ir = lr * 0.65
    d.ellipse(
        [cx - ir, cy - ir, cx + ir, cy + ir],
        fill=(70, 70, 80, 255),
    )
    # lens glass highlight
    hr = ir * 0.35
    hx = cx - ir * 0.3
    hy = cy - ir * 0.3
    d.ellipse(
        [hx - hr, hy - hr, hx + hr, hy + hr],
        fill=(180, 180, 210, 200),
    )

    # ---- recording indicator ----
    dr = size * 0.05
    dx = br - size * 0.15
    dy = bt + size * 0.12
    d.ellipse(
        [dx - dr, dy - dr, dx + dr, dy + dr],
        fill=(255, 40, 40, 255),
    )

    # ---- mount stem ----
    mw = size * 0.16
    mh = size * 0.10
    mx1, mx2 = cx - mw / 2, cx + mw / 2
    my1, my2 = bb, bb + mh
    d.rectangle([mx1, my1, mx2, my2], fill=(45, 45, 50, 255))

    # ---- base plate ----
    pw = size * 0.32
    ph = size * 0.06
    px1, px2 = cx - pw / 2, cx + pw / 2
    py1, py2 = my2, my2 + ph
    _draw_rounded_rect(d,
        [px1, py1, px2, py2],
        radius=int(size * 0.03),
        fill=(65, 65, 70, 255),
    )

    return img


def ensure_icons() -> str:
    """Create the icon files if they don't exist. Returns the path to use."""
    # Generate PNG
    if not os.path.exists(ICON_PNG):
        icon = generate_camera_icon(256)
        icon.save(ICON_PNG, "PNG")

    # Generate ICO (Windows)
    if IS_WINDOWS and not os.path.exists(ICON_FILE):
        icon = generate_camera_icon(256)
        icon.save(ICON_FILE, "ICO", sizes=[(256, 256), (64, 64), (48, 48), (32, 32), (16, 16)])

    return ICON_FILE if IS_WINDOWS else ICON_PNG


# ======================================================================
# Ttk style helpers
# ======================================================================

def configure_styles() -> None:
    """Set up ttk styles for a dark theme."""
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass  # fall back to default

    style.configure(".", background=APP_BG_COLOR, foreground=APP_FG_COLOR)
    style.configure("TFrame", background=APP_BG_COLOR)
    style.configure("TLabel", background=APP_BG_COLOR, foreground=APP_FG_COLOR)
    style.configure("TButton",
                    background=BTN_BG, foreground=APP_FG_COLOR,
                    borderwidth=1, relief=FLAT, padding=(12, 6))
    style.map("TButton",
              background=[("active", BTN_HOVER), ("pressed", BTN_ACTIVE)])
    style.configure("Danger.TButton",
                    background=DANGER_BG, foreground="#ffffff")
    style.map("Danger.TButton",
              background=[("active", DANGER_HOVER)])
    style.configure("Success.TButton",
                    background=SUCCESS_BG, foreground="#ffffff")
    style.configure("TEntry", fieldbackground="#3a3a55", foreground=APP_FG_COLOR)
    style.configure("TListbox", background="#3a3a55", foreground=APP_FG_COLOR)
    style.configure("TLabelframe", background=APP_BG_COLOR, foreground=APP_FG_COLOR)
    style.configure("TLabelframe.Label", background=APP_BG_COLOR, foreground=APP_ACCENT_COLOR)


# ======================================================================
# Face Enrollment Dialog
# ======================================================================

class EnrollmentDialog(Toplevel):
    """Dialog for auto-sampling and enrolling a new face (20 frames)."""

    TARGET_SAMPLES = 20

    def __init__(self, parent: Tk, face_manager: FaceManager,
                 icon_path: str = "") -> None:
        super().__init__(parent)
        self._fm = face_manager
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._samples: list = []        # collected frames
        self._sampling = False          # True while auto-collecting
        self._enrolled = False

        self.title("录入人脸")
        self.geometry("720x680")
        self.resizable(False, False)
        self.configure(bg=APP_BG_COLOR)
        self.transient(parent)

        if icon_path:
            try:
                if IS_WINDOWS:
                    self.iconbitmap(icon_path)
                else:
                    self.iconphoto(True, ImageTk.PhotoImage(file=icon_path))
            except Exception:
                pass

        self._build_ui()
        self._start_camera()
        self._center_on_parent()
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        # Camera preview
        self._preview = Label(self, bg="#000000", text="正在启动摄像头...",
                              fg=APP_FG_COLOR, font=("", 12))
        self._preview.pack(pady=15, padx=15)

        # Instruction
        self._instr_var = StringVar(value="请输入姓名，然后正对摄像头")
        Label(self, textvariable=self._instr_var,
              bg=APP_BG_COLOR, fg=APP_ACCENT_COLOR, font=("", 10)).pack(pady=(0, 5))

        # Progress bar
        self._progress = ttk.Progressbar(self, mode='determinate',
                                         maximum=self.TARGET_SAMPLES, length=400)
        self._progress.pack(pady=5)

        # Status
        self._status_var = StringVar(value="等待录入...")
        Label(self, textvariable=self._status_var,
              bg=APP_BG_COLOR, fg=APP_INFO_COLOR, font=("", 9)).pack(pady=5)

        # Name entry
        name_frame = Frame(self, bg=APP_BG_COLOR)
        name_frame.pack(pady=10)
        Label(name_frame, text="姓名：", bg=APP_BG_COLOR, fg=APP_FG_COLOR,
              font=("", 11)).pack(side=LEFT, padx=(0, 8))
        self._name_var = StringVar()
        self._name_entry = Entry(name_frame, textvariable=self._name_var,
                                 font=("", 12), width=20, bg="#3a3a55",
                                 fg=APP_FG_COLOR, insertbackground=APP_FG_COLOR)
        self._name_entry.pack(side=LEFT)
        self._name_entry.focus_set()

        # Buttons
        btn_frame = Frame(self, bg=APP_BG_COLOR)
        btn_frame.pack(pady=10)
        self._start_btn = ttk.Button(btn_frame, text="开始录入",
                                     command=self._start_sampling,
                                     style="Success.TButton")
        self._start_btn.pack(side=LEFT, padx=8)
        ttk.Button(btn_frame, text="取消",
                   command=self._on_close).pack(side=LEFT, padx=8)

    def _start_camera(self) -> None:
        backend = cv2.CAP_DSHOW if IS_WINDOWS else cv2.CAP_ANY

        def _open(idx):
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened() and backend == cv2.CAP_DSHOW:
                cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
            return cap if cap.isOpened() else None

        self._cap = _open(0)
        if self._cap is None:
            for idx in range(1, 6):
                self._cap = _open(idx)
                if self._cap is not None:
                    break
            else:
                self._status_var.set("无法打开摄像头")
                return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._running = True
        self._update_preview()

    def _start_sampling(self) -> None:
        """Begin auto-collecting frames while a face is visible."""
        name = self._name_var.get().strip()
        if not name:
            messagebox.showwarning("提示", "请先输入姓名", parent=self)
            return
        if self._fm.has_faces and name in self._fm.names():
            messagebox.showwarning("提示", f"姓名「{name}」已存在，请更换", parent=self)
            return

        self._samples = []
        self._sampling = True
        self._start_btn.configure(state=DISABLED)
        self._name_entry.configure(state=DISABLED)
        self._progress["value"] = 0
        self._instr_var.set("自动采样中，请保持面部在镜头内...")

    def _update_preview(self) -> None:
        if not self._running:
            return
        if self._cap is None:
            self.after(30, self._update_preview)
            return

        ret, frame = self._cap.read()
        if not ret:
            self.after(30, self._update_preview)
            return

        # Face detection for visual feedback
        face_found = False
        try:
            from face_manager import _get_cascade
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cascade = _get_cascade()
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5,
                minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE)
            if len(faces) > 0:
                face_found = True
                x, y, w, h = faces[0]
                color = (0, 212, 170) if self._sampling else (68, 136, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, "检测到人脸", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        except Exception:
            pass

        # Auto-sampling: collect one frame every ~100ms when face is visible
        if self._sampling and face_found:
            self._samples.append(frame.copy())
            count = len(self._samples)
            self._progress["value"] = count
            self._status_var.set(f"采样中... {count}/{self.TARGET_SAMPLES}")
            if count >= self.TARGET_SAMPLES:
                self._finish_sampling()
                return

        # Resize for display
        disp_h = 360
        h, w = frame.shape[:2]
        scale = disp_h / h
        disp_w = int(w * scale)
        frame = cv2.resize(frame, (disp_w, disp_h))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(img)
        self._preview.configure(image=photo, text="")
        self._preview.image = photo

        self.after(80, self._update_preview)  # ~12 FPS sampling rate

    def _finish_sampling(self) -> None:
        """Save the collected samples."""
        self._sampling = False
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None

        name = self._name_var.get().strip()
        self._status_var.set("正在保存...")
        self.update_idletasks()

        ok = self._fm.enroll_multi(self._samples, name)
        if not ok:
            messagebox.showerror(
                "录入失败",
                "未检测到足够的人脸样本。\n请确保光线充足，面部正对摄像头。",
                parent=self,
            )
            self._on_close()
            return

        self._enrolled = True
        messagebox.showinfo("成功",
                            f"人脸「{name}」已录入！\n采集 {len(self._samples)} 张样本",
                            parent=self)
        self._on_close()

    def _on_close(self) -> None:
        self._sampling = False
        self._running = False
        if self._cap:
            self._cap.release()
        self.destroy()

    def _center_on_parent(self) -> None:
        self.update_idletasks()
        pw = self.master.winfo_width()
        ph = self.master.winfo_height()
        px = self.master.winfo_rootx()
        py = self.master.winfo_rooty()
        w, h = self.winfo_width(), self.winfo_height()
        x = px + (pw - w) // 2
        y = py + (ph - h) // 2
        self.geometry(f"+{x}+{y}")


# ======================================================================
# Face Management Dialog
# ======================================================================

class FaceManagementDialog(Toplevel):
    """Dialog for viewing and deleting enrolled faces."""

    def __init__(self, parent: Tk, face_manager: FaceManager,
                 on_data_changed: callable = None) -> None:
        super().__init__(parent)
        self._fm = face_manager
        self._on_data_changed = on_data_changed

        self.title("管理人脸")
        self.geometry("600x520")
        self.resizable(True, True)
        self.minsize(500, 400)
        self.configure(bg=APP_BG_COLOR)
        self.transient(parent)
        self.grab_set()

        self._build_ui()
        self._refresh_list()
        self._center_on_parent()
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    def _build_ui(self) -> None:
        # -- Top: list of faces --
        list_frame = Frame(self, bg=APP_BG_COLOR)
        list_frame.pack(fill=BOTH, expand=True, padx=15, pady=(15, 5))

        Label(list_frame, text="已录入人脸：", bg=APP_BG_COLOR,
              fg=APP_ACCENT_COLOR, font=("", 11, "bold")).pack(anchor="w")

        lb_frame = Frame(list_frame, bg=APP_BG_COLOR)
        lb_frame.pack(fill=BOTH, expand=True, pady=5)

        scrollbar = Scrollbar(lb_frame, orient=VERTICAL)
        self._listbox = Listbox(
            lb_frame, yscrollcommand=scrollbar.set,
            selectmode=MULTIPLE if IS_WINDOWS else SINGLE,  # SINGLE is safer cross-platform
            bg="#3a3a55", fg=APP_FG_COLOR,
            font=("Consolas", 11), relief=FLAT,
            selectbackground=APP_ACCENT_COLOR, selectforeground="#000",
            activestyle="none",
        )
        scrollbar.config(command=self._listbox.yview)
        self._listbox.pack(side=LEFT, fill=BOTH, expand=True)
        scrollbar.pack(side=RIGHT, fill=Y)

        self._listbox.bind("<<ListboxSelect>>", self._on_select)

        # -- Detail / preview area --
        detail_frame = Frame(self, bg=APP_BG_COLOR)
        detail_frame.pack(fill=X, padx=15, pady=5)

        self._thumb_label = Label(detail_frame, bg=APP_BG_COLOR, text="选择人脸查看详情",
                                  fg="#888", font=("", 9))
        self._thumb_label.pack(side=LEFT, padx=(0, 15))

        info_frame = Frame(detail_frame, bg=APP_BG_COLOR)
        info_frame.pack(side=LEFT, fill=BOTH, expand=True)
        self._detail_name = Label(info_frame, text="", bg=APP_BG_COLOR,
                                  fg=APP_FG_COLOR, font=("", 12, "bold"), anchor="w")
        self._detail_name.pack(fill=X)
        self._detail_time = Label(info_frame, text="", bg=APP_BG_COLOR,
                                  fg="#888", font=("", 9), anchor="w")
        self._detail_time.pack(fill=X)

        # -- Delete by name --
        del_name_frame = Frame(self, bg=APP_BG_COLOR)
        del_name_frame.pack(fill=X, padx=15, pady=(5, 2))
        Label(del_name_frame, text="按姓名删除：", bg=APP_BG_COLOR,
              fg=APP_FG_COLOR, font=("", 10)).pack(side=LEFT, padx=(0, 8))
        self._del_name_var = StringVar()
        Entry(del_name_frame, textvariable=self._del_name_var,
              font=("", 11), width=18, bg="#3a3a55", fg=APP_FG_COLOR,
              insertbackground=APP_FG_COLOR).pack(side=LEFT, padx=(0, 8))
        ttk.Button(del_name_frame, text="确认删除",
                   command=self._delete_by_name,
                   style="Danger.TButton").pack(side=LEFT)

        # -- Bottom buttons --
        btn_frame = Frame(self, bg=APP_BG_COLOR)
        btn_frame.pack(fill=X, padx=15, pady=(5, 15))

        btn_frame_left = Frame(btn_frame, bg=APP_BG_COLOR)
        btn_frame_left.pack(side=LEFT)
        ttk.Button(btn_frame_left, text="🗑 删除选中",
                   command=self._delete_selected,
                   style="Danger.TButton").pack(side=LEFT, padx=(0, 8))
        ttk.Button(btn_frame_left, text="🔄 刷新",
                   command=self._refresh_list).pack(side=LEFT)

        ttk.Button(btn_frame, text="关闭",
                   command=self.destroy).pack(side=RIGHT)

    # ------------------------------------------------------------------

    def _refresh_list(self) -> None:
        self._listbox.delete(0, END)
        names = self._fm.names()
        for i, name in enumerate(names):
            ts = self._fm.timestamp(i)
            dt = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
            self._listbox.insert(END, f"{i+1:3d}. {name:<16s}  ({dt})")
        if not names:
            self._listbox.insert(END, "  (暂无录入人脸)")

    def _on_select(self, event) -> None:
        sel = self._listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        names = self._fm.names()
        if idx >= len(names):
            return
        name = names[idx]
        ts = self._fm.timestamp(idx)
        dt = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        self._detail_name.configure(text=f"姓名：{name}")
        self._detail_time.configure(text=f"录入时间：{dt}")

        # Show thumbnail
        thumb = self._fm.thumbnail(idx)
        if thumb is not None:
            thumb_rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(thumb_rgb)
            img = img.resize((80, 100), Image.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self._thumb_label.configure(image=photo, text="")
            self._thumb_label.image = photo
        else:
            self._thumb_label.configure(image="", text="无预览")

    def _delete_selected(self) -> None:
        sel = self._listbox.curselection()
        if not sel:
            messagebox.showinfo("提示", "请先在列表中选择要删除的人脸", parent=self)
            return

        idx = sel[0]
        names = self._fm.names()
        if idx >= len(names):
            return
        name = names[idx]

        if not messagebox.askyesno(
            "确认删除",
            f"确定要删除人脸「{name}」吗？\n\n此操作不可撤销。",
            parent=self,
        ):
            return

        self._fm.delete_by_index(idx)
        self._refresh_list()
        self._detail_name.configure(text="")
        self._detail_time.configure(text="")
        self._thumb_label.configure(image="", text="已删除")
        if self._on_data_changed:
            self._on_data_changed()

    def _delete_by_name(self) -> None:
        name = self._del_name_var.get().strip()
        if not name:
            messagebox.showinfo("提示", "请输入要删除的姓名", parent=self)
            return

        # Check existence (case-insensitive)
        names_lower = [n.lower() for n in self._fm.names()]
        if name.lower() not in names_lower:
            messagebox.showwarning("未找到", f"未找到姓名为「{name}」的人脸记录", parent=self)
            return

        if not messagebox.askyesno(
            "确认删除",
            f"确定要删除「{name}」的所有人脸记录吗？\n\n此操作不可撤销。",
            parent=self,
        ):
            return

        count = self._fm.delete_by_name(name)
        self._del_name_var.set("")
        self._refresh_list()
        messagebox.showinfo("已删除", f"已删除 {count} 条「{name}」的记录", parent=self)
        if self._on_data_changed:
            self._on_data_changed()

    def _center_on_parent(self) -> None:
        self.update_idletasks()
        pw = self.master.winfo_width()
        ph = self.master.winfo_height()
        px = self.master.winfo_rootx()
        py = self.master.winfo_rooty()
        w, h = self.winfo_width(), self.winfo_height()
        x = px + (pw - w) // 2
        y = py + (ph - h) // 2
        self.geometry(f"+{x}+{y}")


# ======================================================================
# Main Application Window
# ======================================================================

class SurveillanceApp:
    """Root application window."""

    def __init__(self) -> None:
        # ---- generate icon files before anything else ----
        self._icon_path = ensure_icons()

        # ---- create root window ----
        self.root = Tk()

        # ---- set icon IMMEDIATELY (before window maps, for taskbar) ----
        self._apply_icon()

        # ---- Windows: AppUserModelID for taskbar icon association ----
        if IS_WINDOWS:
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                    "SurveillanceApp.Camera"
                )
            except Exception:
                pass

        self.root.title(WINDOW_TITLE)
        self.root.minsize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)
        self.root.configure(bg=APP_BG_COLOR)

        # ---- model ----
        self._fm = FaceManager()
        self._monitor = MonitorEngine(self._fm)

        # ---- styles ----
        configure_styles()

        # ---- UI ----
        self._setup_ui()

        # ---- monitor callbacks ----
        self._monitor.on_state_change = self._on_monitor_state_change
        self._monitor.on_recording_start = self._on_recording_start
        self._monitor.on_recording_stop = self._on_recording_stop

        # ---- frame polling ----
        self._polling = True
        self._poll_frame()

        # ---- centre window ----
        self._center_window()

        # ---- handle close ----
        self.root.protocol("WM_DELETE_WINDOW", self._on_app_close)

    def _apply_icon(self) -> None:
        """Set the window/taskbar icon using all available methods."""
        ico = self._icon_path
        try:
            if IS_WINDOWS and ico.endswith(".ico"):
                # Method 1: iconbitmap (sets window class icon for taskbar)
                self.root.iconbitmap(default=ico)
                # Method 2: also try wm iconbitmap at the Tcl level
                self.root.tk.call("wm", "iconbitmap", self.root._w, ico)
            else:
                icon_img = ImageTk.PhotoImage(file=ICON_PNG)
                self.root.iconphoto(True, icon_img)
                self._icon_img = icon_img
        except Exception:
            pass

    # ==================================================================
    # UI construction
    # ==================================================================

    def _setup_ui(self) -> None:
        """Build the entire window layout."""

        # ---- main container (grid: camera left, panel right) ----
        self._main_frame = Frame(self.root, bg=APP_BG_COLOR)
        self._main_frame.pack(fill=BOTH, expand=True, padx=8, pady=8)
        self._main_frame.grid_columnconfigure(0, weight=1)  # camera expands
        self._main_frame.grid_columnconfigure(1, weight=0)  # panel fixed
        self._main_frame.grid_rowconfigure(0, weight=1)

        # ---- camera area (left, expands) ----
        cam_frame = Frame(self._main_frame, bg="#000000",
                          highlightthickness=1, highlightbackground="#444")
        cam_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self._cam_label = Label(cam_frame, bg="#000000",
                                text="📷 监控未启动\n\n点击「开始监控」启动摄像头",
                                fg="#666", font=("", 14))
        self._cam_label.pack(fill=BOTH, expand=True)

        # ---- right-side control panel (fixed width) ----
        panel = Frame(self._main_frame, bg=CARD_BG, width=260)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)

        self._build_control_panel(panel)

        # ---- status bar ----
        status_frame = Frame(self.root, bg="#1a1a2e", height=32)
        status_frame.pack(fill=X, side=BOTTOM)
        status_frame.pack_propagate(False)

        self._status_var = StringVar(value="就绪 — 点击「开始监控」启动")
        Label(status_frame, textvariable=self._status_var,
              bg="#1a1a2e", fg="#888", font=("", 9),
              anchor="w", padx=12).pack(fill=BOTH, expand=True)

        self._rec_status_var = StringVar(value="")
        Label(status_frame, textvariable=self._rec_status_var,
              bg="#1a1a2e", fg=APP_WARNING_COLOR, font=("", 9, "bold"),
              anchor="e", padx=12).pack(fill=BOTH, expand=True)

    def _build_control_panel(self, parent: Frame) -> None:
        """Populate the right-hand control panel."""
        # Title
        Label(parent, text="控制面板", bg=CARD_BG, fg=APP_ACCENT_COLOR,
              font=("", 12, "bold"), pady=10).pack()

        # Separator
        ttk.Separator(parent, orient=HORIZONTAL).pack(fill=X, padx=12)

        # Monitor toggle
        btn_area = Frame(parent, bg=CARD_BG)
        btn_area.pack(fill=X, padx=12, pady=12)

        self._start_btn = ttk.Button(btn_area, text="▶  开始监控",
                                     command=self._toggle_monitoring,
                                     style="Success.TButton")
        self._start_btn.pack(fill=X, pady=3)
        self._stop_btn = ttk.Button(btn_area, text="⏹  停止监控",
                                    command=self._toggle_monitoring,
                                    state=DISABLED)
        self._stop_btn.pack(fill=X, pady=3)

        self._monitoring_label = Label(btn_area, text="● 监控关闭",
                                       bg=CARD_BG, fg="#888", font=("", 9))
        self._monitoring_label.pack(pady=(4, 0))

        # Stranger alert indicator
        self._alert_frame = Frame(parent, bg=CARD_BG)
        self._alert_frame.pack(fill=X, padx=12, pady=(0, 4))
        self._alert_label = Label(
            self._alert_frame, text="", bg=CARD_BG,
            fg=APP_WARNING_COLOR, font=("", 11, "bold"),
        )
        self._alert_label.pack()

        # Recording info
        self._rec_info_var = StringVar(value="")
        Label(parent, textvariable=self._rec_info_var,
              bg=CARD_BG, fg=APP_WARNING_COLOR, font=("", 8),
              wraplength=240).pack(fill=X, padx=12)

        ttk.Separator(parent, orient=HORIZONTAL).pack(fill=X, padx=12, pady=8)

        # Face management
        Label(parent, text="人脸管理", bg=CARD_BG, fg=APP_ACCENT_COLOR,
              font=("", 11, "bold")).pack(pady=(0, 6))

        self._enroll_btn = ttk.Button(parent, text="📷  录入人脸",
                                      command=self._open_enroll_dialog)
        self._enroll_btn.pack(fill=X, padx=12, pady=3)

        self._manage_btn = ttk.Button(parent, text="👤  管理人脸",
                                      command=self._open_manage_dialog)
        self._manage_btn.pack(fill=X, padx=12, pady=3)

        # Face count
        self._face_count_var = StringVar(
            value=f"已录入：{self._fm.count} 张人脸"
        )
        Label(parent, textvariable=self._face_count_var,
              bg=CARD_BG, fg="#999", font=("", 9)).pack(pady=(6, 0))

        ttk.Separator(parent, orient=HORIZONTAL).pack(fill=X, padx=12, pady=8)

        # Recordings
        Label(parent, text="录像文件", bg=CARD_BG, fg=APP_ACCENT_COLOR,
              font=("", 11, "bold")).pack(pady=(0, 6))
        ttk.Button(parent, text="📁  打开录像目录",
                   command=self._open_recordings_dir).pack(fill=X, padx=12, pady=3)

        self._rec_count_var = StringVar(value="")
        self._update_rec_count()
        Label(parent, textvariable=self._rec_count_var,
              bg=CARD_BG, fg="#999", font=("", 9)).pack(pady=(6, 0))

        # Spacer
        Frame(parent, bg=CARD_BG, height=20).pack(fill=X)

    # ==================================================================
    # Monitoring lifecycle
    # ==================================================================

    def _toggle_monitoring(self) -> None:
        if self._monitor.state == "idle":
            self._start_monitoring()
        else:
            self._stop_monitoring()

    def _start_monitoring(self) -> None:
        try:
            self._monitor.start()
        except RuntimeError as exc:
            messagebox.showerror("摄像头错误", str(exc))
            return

        self._start_btn.configure(state=DISABLED)
        self._stop_btn.configure(state=NORMAL)
        self._monitoring_label.configure(text="● 监控运行中", fg=APP_ACCENT_COLOR)
        self._status_var.set("监控运行中...")
        self._cam_label.configure(text="", bg="#000000")

    def _stop_monitoring(self) -> None:
        self._monitor.stop()

        self._start_btn.configure(state=NORMAL)
        self._stop_btn.configure(state=DISABLED)
        self._monitoring_label.configure(text="● 监控关闭", fg="#888")
        self._alert_label.configure(text="")
        self._rec_info_var.set("")
        self._status_var.set("监控已停止")
        self._rec_status_var.set("")
        self._cam_label.configure(
            text="📷 监控未启动\n\n点击「开始监控」启动摄像头",
            fg="#666", font=("", 14), image="", bg="#000000",
        )
        self._cam_label.image = None

    # ---- monitor callbacks (from background thread) ----

    def _on_monitor_state_change(self, state: str, info: dict) -> None:
        self.root.after(0, self._sync_state_ui, state)

    def _sync_state_ui(self, state: str) -> None:
        if state == "alerting":
            cd = self._monitor.alert_countdown
            self._alert_label.configure(
                text=f"!! 你是谁  ({int(cd) + 1}s)",
                fg=APP_WARNING_COLOR,
            )
        elif state == "recording":
            self._alert_label.configure(text="[REC] 录像中 - 你是谁", fg=APP_WARNING_COLOR)
            self._rec_status_var.set("[REC]")
        elif state == "monitoring":
            self._alert_label.configure(text="")
            self._rec_status_var.set("")
        else:
            self._alert_label.configure(text="")
            self._rec_status_var.set("")

    def _on_recording_start(self, path: str) -> None:
        self.root.after(0, self._sync_recording_start, path)

    def _sync_recording_start(self, path: str) -> None:
        fname = os.path.basename(path)
        self._rec_info_var.set(f"● 录像中：{fname}")
        self._status_var.set(f"录像中 → {fname}")
        self._update_rec_count()

    def _on_recording_stop(self, path: str) -> None:
        self.root.after(0, self._sync_recording_stop, path)

    def _sync_recording_stop(self, path: str) -> None:
        self._rec_info_var.set(f"✓ 已保存：{os.path.basename(path)}")
        self._status_var.set("监控运行中...")
        self._rec_status_var.set("")
        self._update_rec_count()

    # ==================================================================
    # Frame polling (GUI thread)
    # ==================================================================

    def _poll_frame(self) -> None:
        """Continuously fetch frames from the monitor and display them."""
        if not self._polling:
            return
        state = self._monitor.state
        if state != "idle":
            frame = self._monitor.get_frame(timeout=0.02)
            if frame is not None:
                self._display_frame(frame)
            # Keep the alert countdown in sync while alerting
            if state == "alerting":
                cd = self._monitor.alert_countdown
                self._alert_label.configure(
                    text=f"!! 你是谁  ({int(cd) + 1}s)",
                    fg=APP_WARNING_COLOR,
                )
        if self._polling:
            self.root.after(30, self._poll_frame)

    def _display_frame(self, frame: np.ndarray) -> None:
        """Render an OpenCV BGR frame onto the camera label."""
        # Get the label size
        self._cam_label.update_idletasks()
        lbl_w = self._cam_label.winfo_width()
        lbl_h = self._cam_label.winfo_height()
        if lbl_w < 10 or lbl_h < 10:
            lbl_w, lbl_h = 640, 480

        h, w = frame.shape[:2]
        scale = min(lbl_w / w, lbl_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(img)
        self._cam_label.configure(image=photo, bg="#000000")
        self._cam_label.image = photo

    # ==================================================================
    # Dialog openers
    # ==================================================================

    def _open_enroll_dialog(self) -> None:
        if self._monitor.state != "idle":
            if not messagebox.askyesno(
                "提示",
                "录入人脸前需要停止监控。\n是否停止监控并继续？",
            ):
                return
            self._stop_monitoring()

        EnrollmentDialog(self.root, self._fm, self._icon_path)
        self._refresh_face_count()

    def _open_manage_dialog(self) -> None:
        FaceManagementDialog(
            self.root, self._fm,
            on_data_changed=self._refresh_face_count,
        )
        self._refresh_face_count()

    def _refresh_face_count(self) -> None:
        self._face_count_var.set(f"已录入：{self._fm.count} 张人脸")

    def _open_recordings_dir(self) -> None:
        path = RECORDINGS_DIR
        if IS_WINDOWS:
            os.startfile(path)
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", path])
        else:
            import subprocess
            subprocess.Popen(["xdg-open", path])

    def _update_rec_count(self) -> None:
        try:
            files = [
                f for f in os.listdir(RECORDINGS_DIR)
                if f.endswith(".mp4")
            ]
            self._rec_count_var.set(f"共 {len(files)} 个录像文件")
        except Exception:
            self._rec_count_var.set("")

    # ==================================================================
    # Window management
    # ==================================================================

    def _center_window(self) -> None:
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.root.geometry(f"{WINDOW_MIN_WIDTH}x{WINDOW_MIN_HEIGHT}+{x}+{y}")

    def _on_app_close(self) -> None:
        self._polling = False
        if self._monitor.state != "idle":
            self._stop_monitoring()
        self.root.destroy()

    # ==================================================================
    # Run
    # ==================================================================

    def run(self) -> None:
        self.root.mainloop()


# ---------------------------------------------------------------------------
