"""
Surveillance App Configuration
"""

import os
import sys

# ---- Detect if running from PyInstaller EXE ----
IS_FROZEN = getattr(sys, 'frozen', False)

# ---- Persistent data root ----
if IS_FROZEN:
    # Running as EXE → use %APPDATA% so data survives across sessions
    if sys.platform == "win32":
        _DATA_ROOT = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")),
                                  "SurveillanceApp")
    elif sys.platform == "darwin":
        _DATA_ROOT = os.path.join(os.path.expanduser("~"),
                                  "Library", "Application Support", "SurveillanceApp")
    else:
        _DATA_ROOT = os.path.join(os.path.expanduser("~"),
                                  ".local", "share", "surveillance_app")
else:
    # Running from source → use project directory
    _DATA_ROOT = os.path.dirname(os.path.abspath(__file__))

# ---- Paths ----
BASE_DIR = _DATA_ROOT
FACES_DIR = os.path.join(BASE_DIR, "faces")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
DB_FILE = os.path.join(BASE_DIR, "face_db.pkl")
ICON_FILE = os.path.join(BASE_DIR, "camera.ico")
ICON_PNG = os.path.join(BASE_DIR, "camera.png")

# ---- Platform ----
IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")
IS_MAC = sys.platform == "darwin"

# Ensure directories exist
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(RECORDINGS_DIR, exist_ok=True)

# ---- Recognition Settings ----
RECOGNITION_TOLERANCE = 0.5       # kept for compatibility (unused by LBPH)
LBPH_THRESHOLD = 80.0             # LBPH confidence threshold (lower=stricter, 50-100 typical)
STRANGER_ALERT_SECONDS = 5        # Seconds before recording starts
POST_STRANGER_RECORD_SECONDS = 10 # Extra recording after stranger leaves

# ---- Camera Settings ----
CAMERA_INDEX = 0                  # Default camera device index
FRAME_PROCESS_INTERVAL = 3        # Process every Nth frame for face detection
FRAME_SCALE = 0.25                # Scale factor for faster face processing
DISPLAY_WIDTH = 800               # Display width (maintains aspect ratio)
RECORDING_FPS = 20.0              # Output video FPS
RECORDING_CODEC = "mp4v"          # MP4 codec (H.264-compatible)

# ---- UI Settings ----
WINDOW_TITLE = "监控摄像头"
WINDOW_MIN_WIDTH = 960
WINDOW_MIN_HEIGHT = 640
CONTROL_PANEL_WIDTH = 280
APP_THEME_COLOR = "#1a1a2e"
APP_BG_COLOR = "#2d2d44"
APP_FG_COLOR = "#e0e0e0"
APP_ACCENT_COLOR = "#00d4aa"
APP_WARNING_COLOR = "#ff4444"
APP_INFO_COLOR = "#4488ff"
