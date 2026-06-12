"""
Monitor Engine — captures frames from the webcam, runs face recognition,
tracks strangers, and handles video recording.

Runs entirely in a background daemon thread.  Communicates with the GUI
via a thread-safe queue and callback functions.
"""

import os
import queue
import threading
import time
from datetime import datetime
from typing import Optional, Callable, Tuple, List

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import (
    CAMERA_INDEX,
    FRAME_PROCESS_INTERVAL,
    FRAME_SCALE,
    IS_WINDOWS,
    RECORDINGS_DIR,
    RECORDING_CODEC,
    RECORDING_FPS,
    STRANGER_ALERT_SECONDS,
    POST_STRANGER_RECORD_SECONDS,
)
from face_manager import FaceManager

# ---------------------------------------------------------------------------
# States for the monitoring state machine
# ---------------------------------------------------------------------------
STATE_IDLE = "idle"
STATE_MONITORING = "monitoring"
STATE_ALERTING = "alerting"     # stranger present, < 5 s
STATE_RECORDING = "recording"   # stranger present > 5 s


class MonitorEngine:
    """
    Background engine that owns the camera and the face-processing loop.
    """

    def __init__(self, face_manager: FaceManager) -> None:
        self._fm = face_manager
        self._cap: Optional[cv2.VideoCapture] = None

        # ---- state ----
        self._running = False
        self._state = STATE_IDLE
        self._lock = threading.RLock()

        # stranger timing
        self._stranger_first_seen: Optional[float] = None
        self._stranger_gone_time: Optional[float] = None
        self._alert_countdown: float = 0.0
        self._pending_recording: bool = False

        # recording
        self._writer: Optional[cv2.VideoWriter] = None
        self._recording_path: str = ""

        # latest annotated frame for GUI
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._latest_info: dict = {}  # extra info for the GUI

        # ---- thread ----
        self._thread: Optional[threading.Thread] = None

        # ---- callbacks (called from background thread) ----
        self.on_state_change: Optional[Callable[[str, dict], None]] = None
        self.on_recording_start: Optional[Callable[[str], None]] = None
        self.on_recording_stop: Optional[Callable[[str], None]] = None

    # ==================================================================
    # Public API
    # ==================================================================

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._state == STATE_RECORDING

    @property
    def recording_path(self) -> str:
        with self._lock:
            return self._recording_path

    @property
    def alert_countdown(self) -> float:
        with self._lock:
            return self._alert_countdown

    # ---- start / stop -------------------------------------------------

    def start(self) -> None:
        """Open the camera and launch the background processing loop."""
        if self._running:
            return

        # On Windows use DirectShow for more reliable camera access
        backend = cv2.CAP_DSHOW if IS_WINDOWS else cv2.CAP_ANY

        def _open_camera(idx: int) -> Optional[cv2.VideoCapture]:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened() and backend == cv2.CAP_DSHOW:
                # Fallback: try without DirectShow
                cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
            return cap if cap.isOpened() else None

        self._cap = _open_camera(CAMERA_INDEX)
        if self._cap is None:
            for idx in range(1, 6):
                self._cap = _open_camera(idx)
                if self._cap is not None:
                    break
            else:
                raise RuntimeError(
                    "无法打开摄像头。\n"
                    "请确认摄像头已连接且未被其他程序占用。"
                )

        # Set camera properties for smoother capture
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap.set(cv2.CAP_PROP_FPS, 30)

        self._running = True
        self._set_state(STATE_MONITORING)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop monitoring and release the camera."""
        self._running = False

        # Release camera FIRST — unblocks any pending cap.read() in the
        # background thread so it can exit cleanly.
        cap_to_release = None
        with self._lock:
            if self._cap is not None:
                cap_to_release = self._cap
                self._cap = None

        if cap_to_release is not None:
            cap_to_release.release()

        # Now join the thread (cap.read() is unblocked)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        self._stop_recording()
        self._set_state(STATE_IDLE)

        # Drain the queue
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    # ---- frame for GUI ------------------------------------------------

    def get_frame(self, timeout: float = 0.05) -> Optional[np.ndarray]:
        """Non-blocking — returns the latest annotated frame or None."""
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # ---- recording control (manual override) --------------------------

    def manual_start_recording(self) -> str:
        """Start recording regardless of stranger state."""
        return self._start_recording()

    def manual_stop_recording(self) -> None:
        """Stop recording manually."""
        self._stop_recording()

    # ==================================================================
    # Internal: background loop
    # ==================================================================

    def _loop(self) -> None:
        frame_idx = 0
        while self._running:
            # Snapshot _cap under lock so stop() can safely null it
            with self._lock:
                cap = self._cap
            if cap is None:
                break

            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_idx += 1

            # ---- push display frame FIRST (never block the GUI) ----
            display = frame.copy()
            self._draw_overlays(display)

            try:
                self._frame_queue.put_nowait(display)
            except queue.Full:
                try:
                    self._frame_queue.get_nowait()
                    self._frame_queue.put_nowait(display)
                except queue.Empty:
                    pass

            # ---- write recording frame ----
            with self._lock:
                recording = self._state == STATE_RECORDING
                writer = self._writer if recording else None
            if writer is not None:
                writer.write(frame)

            # ---- face processing LAST (every Nth frame, never blocks GUI) ----
            if frame_idx % FRAME_PROCESS_INTERVAL == 0:
                try:
                    self._detect_and_track(frame)
                except Exception:
                    pass  # Don't let face-rec errors kill the loop

            # ---- start recording outside the lock (avoid blocking) ----
            if self._pending_recording:
                self._pending_recording = False
                self._start_recording()
                self._set_state(STATE_RECORDING)

    # ==================================================================
    # Face detection + stranger tracking
    # ==================================================================

    def _detect_and_track(self, frame: np.ndarray) -> None:
        """Run face recognition on a down-scaled copy and update timers."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (int(w * FRAME_SCALE), int(h * FRAME_SCALE)))
        names, all_locs, unknown_locs = self._fm.recognize(small)

        # Scale locations back to full-frame coordinates
        scale = 1.0 / FRAME_SCALE
        unknown_full = [
            (int(t * scale), int(r * scale), int(b * scale), int(l * scale))
            for (t, r, b, l) in unknown_locs
        ]
        known_full = [
            (int(t * scale), int(r * scale), int(b * scale), int(l * scale))
            for (t, r, b, l) in all_locs
            if (t, r, b, l) not in {(ut, ur, ub, ul) for (ut, ur, ub, ul) in unknown_locs}
        ]

        with self._lock:
            self._latest_info["names"] = names
            self._latest_info["all_locations"] = [
                (int(t * scale), int(r * scale), int(b * scale), int(l * scale))
                for (t, r, b, l) in all_locs
            ]
            self._latest_info["unknown_locations"] = unknown_full
            self._latest_info["known_locations"] = known_full

            now = time.time()

            if unknown_full:
                # Stranger(s) present
                if self._stranger_first_seen is None:
                    self._stranger_first_seen = now
                elapsed = now - self._stranger_first_seen
                self._alert_countdown = max(0.0, STRANGER_ALERT_SECONDS - elapsed)

                if elapsed >= STRANGER_ALERT_SECONDS and self._state != STATE_RECORDING:
                    self._pending_recording = True
                    self._alert_countdown = 0.0
                elif self._state != STATE_RECORDING:
                    self._set_state(STATE_ALERTING)

                # Reset stranger-gone timer
                self._stranger_gone_time = None
            else:
                # No strangers
                if self._stranger_first_seen is not None:
                    self._stranger_gone_time = now
                self._stranger_first_seen = None
                self._alert_countdown = 0.0

                # Post-stranger recording buffer
                if self._stranger_gone_time is not None and self._state == STATE_RECORDING:
                    if now - self._stranger_gone_time >= POST_STRANGER_RECORD_SECONDS:
                        self._stop_recording()
                        self._stranger_gone_time = None
                        self._set_state(STATE_MONITORING)
                elif self._state == STATE_ALERTING:
                    self._set_state(STATE_MONITORING)

    # ==================================================================
    # Drawing overlay on display frame
    # ==================================================================

    def _draw_overlays(self, frame: np.ndarray) -> None:
        """Draw face boxes, names, and alert text onto the frame."""
        with self._lock:
            info = dict(self._latest_info)
            state = self._state
            countdown = int(self._alert_countdown) + 1

        all_locs = info.get("all_locations", [])
        unknown_set = {(t, r, b, l) for (t, r, b, l) in info.get("unknown_locations", [])}
        names = info.get("names", [])

        # ---- Collect all PIL text elements to draw in ONE pass ----
        pil_items = []  # (text, (x, y), rgb_color, font_size, center)

        # Face labels
        for idx, (top, right, bottom, left) in enumerate(all_locs):
            is_unknown = (top, right, bottom, left) in unknown_set
            color = (60, 60, 255) if is_unknown else (0, 212, 170)  # BGR
            label = names[idx] if idx < len(names) else "?"
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            pil_items.append((label, (left, top - 22), color, 16, False))

        # Alert banner
        if state == STATE_ALERTING:
            self._draw_banner_bg(frame, (60, 60, 255))
            pil_items.append((f"!! 你是谁  ({countdown}s)",
                            (frame.shape[1] // 2, 30), (255, 255, 255), 22, True))
        elif state == STATE_RECORDING:
            self._draw_banner_bg(frame, (60, 60, 255))
            pil_items.append(("!! 你是谁  [REC]",
                            (frame.shape[1] // 2, 30), (255, 255, 255), 22, True))
            self._draw_recording_indicator(frame)

        # ---- Render all PIL text in ONE pass ----
        if pil_items:
            _pil_text_batch(frame, pil_items)

    @staticmethod
    def _draw_banner_bg(frame: np.ndarray, color: tuple) -> None:
        """Semi-transparent black bar at top."""
        h, w = frame.shape[:2]
        bar_h = 60
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.line(frame, (0, bar_h), (w, bar_h), color, 2)

    @staticmethod
    def _draw_recording_indicator(frame: np.ndarray) -> None:
        """Blinking red dot + 'REC' at top-right."""
        h, w = frame.shape[:2]
        dot_x = w - 60
        dot_y = 30
        if int(time.time()) % 2 == 0:
            cv2.circle(frame, (dot_x, dot_y), 10, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (dot_x - 55, dot_y + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    # ==================================================================
    # Recording
    # ==================================================================

    def _start_recording(self) -> str:
        """Begin writing video to a timestamped file. Returns the path."""
        with self._lock:
            if self._writer is not None:
                return self._recording_path  # already recording

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(RECORDINGS_DIR, f"recording_{ts}.mp4")

            if self._cap is None:
                return ""

            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*RECORDING_CODEC)
            self._writer = cv2.VideoWriter(path, fourcc, RECORDING_FPS, (w, h))
            self._recording_path = path

        if self.on_recording_start:
            self.on_recording_start(path)
        return path

    def _stop_recording(self) -> None:
        """Finalise and close the video file."""
        with self._lock:
            if self._writer is None:
                return
            self._writer.release()
            self._writer = None
            path = self._recording_path
            self._recording_path = ""

        if self.on_recording_stop and path:
            self.on_recording_stop(path)

    # ==================================================================
    # State machine helper
    # ==================================================================

    def _set_state(self, new_state: str) -> None:
        old_state: str
        with self._lock:
            old_state = self._state
            if old_state == new_state:
                return
            self._state = new_state

        if self.on_state_change:
            self.on_state_change(new_state, {"previous": old_state})


# ======================================================================
# PIL-based text overlay (supports Chinese / CJK characters)
# ======================================================================

_cjk_font_path = None  # cached font file path


def _get_cjk_font(size: int = 20) -> ImageFont.FreeTypeFont:
    """Return a PIL font that supports Chinese characters."""
    global _cjk_font_path
    if _cjk_font_path is None:
        for fp in [
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/msyh.ttf",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]:
            if os.path.exists(fp):
                _cjk_font_path = fp
                break
    if _cjk_font_path is None:
        return ImageFont.load_default()
    return ImageFont.truetype(_cjk_font_path, size)


def _pil_text_batch(frame: np.ndarray,
                    items: list) -> None:
    """
    Draw all text items onto *frame* in a single PIL pass.

    Each item: (text, (x, y), bgr_color, font_size, center_bool)
    """
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)

        for text, pos, bgr_color, font_size, center in items:
            try:
                font = _get_cjk_font(font_size)
            except Exception:
                font = ImageFont.load_default()

            pil_color = (bgr_color[2], bgr_color[1], bgr_color[0])
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]

            if center:
                x, y = pos[0] - tw // 2, pos[1] - th // 2
            else:
                x, y = pos

            # Background pill
            draw.rectangle([x - 4, y - 2, x + tw + 4, y + th + 2], fill=(0, 0, 0))
            draw.text((x, y), text, font=font, fill=pil_color)

        result = np.array(pil_img)
        frame[:] = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    except Exception:
        pass  # Never let drawing crash the loop
