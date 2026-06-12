#!/usr/bin/env python3
"""
Surveillance Camera App — Entry Point
=====================================
PC-camera-based face-recognition monitoring application.

- Recognises the owner's face → no action.
- Detects a stranger → shows "你是谁" alert.
- If the stranger remains for 5 seconds → auto-records video.
- Recordings saved to ./recordings/ directory.

Requires:
    pip install -r requirements.txt
"""

import sys
import os

# Ensure the project directory is on sys.path so imports work from any CWD
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


def check_dependencies() -> bool:
    """Return True when all required packages are importable."""
    missing = []

    try:
        import cv2  # noqa: F401
        cv2.face.LBPHFaceRecognizer_create()  # verify contrib module
    except Exception:
        missing.append("opencv-contrib-python")

    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        missing.append("Pillow")

    if missing:
        print("=" * 55)
        print("  缺少必要的依赖包：")
        for pkg in missing:
            print(f"    - {pkg}")
        print()
        print("  请运行以下命令安装：")
        print(f"    pip install {' '.join(missing)}")
        print("=" * 55)
        return False
    return True


def prevent_sleep() -> callable:
    """
    Prevent the system from sleeping / suspending while the app runs.

    Returns a cleanup function that restores normal sleep behaviour.
    On platforms where this isn't supported the cleanup is a no-op.
    """
    cleanup = lambda: None  # noqa: E731

    if sys.platform == "win32":
        try:
            import ctypes
            # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000002)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000002)

            def _restore_win():
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            cleanup = _restore_win
        except Exception:
            pass

    elif sys.platform == "darwin":
        import subprocess
        try:
            proc = subprocess.Popen(
                ["caffeinate", "-d", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            def _restore_mac():
                proc.terminate()
                proc.wait(timeout=2)
            cleanup = _restore_mac
        except Exception:
            pass

    else:
        # Linux — try systemd-inhibit if available
        import subprocess
        try:
            proc = subprocess.Popen(
                ["systemd-inhibit", "--what=sleep:idle",
                 "--who=SurveillanceApp", "--why=Monitoring active",
                 "--mode=block", "sleep", "9999999"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            def _restore_linux():
                proc.terminate()
                proc.wait(timeout=2)
            cleanup = _restore_linux
        except Exception:
            pass

    return cleanup


def main() -> None:
    """Launch the surveillance application."""
    print("正在启动监控摄像头应用...")

    if not check_dependencies():
        input("\n按 Enter 键退出...")
        sys.exit(1)

    # Prevent system sleep during monitoring
    restore_sleep = prevent_sleep()

    from gui_app import SurveillanceApp

    app = SurveillanceApp()
    try:
        app.run()
    finally:
        restore_sleep()


if __name__ == "__main__":
    main()
