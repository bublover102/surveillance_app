"""
Unit tests for the Surveillance Camera App (dlib / face_recognition edition).

Run: python test_surveillance.py
"""

import sys
import os
import unittest
import tempfile
import time
from unittest.mock import patch, MagicMock

import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


class TestConfig(unittest.TestCase):
    """Test the configuration module."""

    def test_directories_exist(self):
        import config
        self.assertTrue(os.path.isdir(config.FACES_DIR))
        self.assertTrue(os.path.isdir(config.RECORDINGS_DIR))

    def test_paths_absolute(self):
        import config
        for attr in ['BASE_DIR', 'FACES_DIR', 'RECORDINGS_DIR', 'DB_FILE']:
            path = getattr(config, attr)
            self.assertTrue(os.path.isabs(path), f"{attr} not absolute: {path}")

    def test_settings_types(self):
        import config
        self.assertIsInstance(config.RECOGNITION_TOLERANCE, float)
        self.assertIsInstance(config.STRANGER_ALERT_SECONDS, int)
        self.assertIsInstance(config.CAMERA_INDEX, int)
        self.assertIsInstance(config.FRAME_SCALE, float)
        self.assertIsInstance(config.RECORDING_FPS, float)
        self.assertIsInstance(config.RECORDING_CODEC, str)

    def test_platform_detection(self):
        import config
        self.assertIsInstance(config.IS_WINDOWS, bool)
        self.assertIsInstance(config.IS_LINUX, bool)
        self.assertIsInstance(config.IS_MAC, bool)
        self.assertEqual(sum([config.IS_WINDOWS, config.IS_LINUX, config.IS_MAC]), 1)

    def test_tolerance_range(self):
        import config
        self.assertGreaterEqual(config.RECOGNITION_TOLERANCE, 0.0)
        self.assertLessEqual(config.RECOGNITION_TOLERANCE, 1.0)

    def test_ui_colors_valid(self):
        import config
        for attr in ['APP_THEME_COLOR', 'APP_BG_COLOR', 'APP_FG_COLOR',
                      'APP_ACCENT_COLOR', 'APP_WARNING_COLOR', 'APP_INFO_COLOR']:
            color = getattr(config, attr)
            self.assertTrue(color.startswith('#'), f"{attr} not hex: {color}")
            self.assertEqual(len(color), 7)


class TestFaceManager(unittest.TestCase):
    """Test FaceManager with dlib/face_recognition."""

    def setUp(self):
        import config
        import face_manager
        self._orig_config_db = config.DB_FILE
        self._orig_fm_db = face_manager.DB_FILE
        self._tmpdir = tempfile.TemporaryDirectory()
        config.DB_FILE = os.path.join(self._tmpdir.name, "face_db.pkl")
        face_manager.DB_FILE = config.DB_FILE

    def tearDown(self):
        import config
        import face_manager
        config.DB_FILE = self._orig_config_db
        face_manager.DB_FILE = self._orig_fm_db
        self._tmpdir.cleanup()

    def test_init_empty(self):
        from face_manager import FaceManager
        fm = FaceManager()
        self.assertEqual(fm.count, 0)
        self.assertFalse(fm.has_faces)
        self.assertEqual(fm.names(), [])

    def test_enroll_duplicate_name(self):
        from face_manager import FaceManager
        fm = FaceManager()
        fake_enc = np.random.rand(128).astype(np.float64)
        fm._encodings = [fake_enc]
        fm._names = ["Alice"]
        fm._timestamps = [time.time()]
        fm._thumbnails = [np.zeros((10, 10, 3), dtype=np.uint8)]
        fm._dirty = True
        fm._save()
        # Enroll with same name — should fail before face detection
        black = np.zeros((200, 200, 3), dtype=np.uint8)
        self.assertFalse(fm.enroll(black, "Alice"))

    def test_delete_by_index_bounds(self):
        from face_manager import FaceManager
        fm = FaceManager()
        self.assertFalse(fm.delete_by_index(-1))
        self.assertFalse(fm.delete_by_index(0))

    def test_delete_by_name_empty(self):
        from face_manager import FaceManager
        fm = FaceManager()
        self.assertEqual(fm.delete_by_name("nobody"), 0)

    def test_thumbnail_out_of_bounds(self):
        from face_manager import FaceManager
        fm = FaceManager()
        self.assertIsNone(fm.thumbnail(-1))
        self.assertIsNone(fm.thumbnail(0))

    def test_timestamp_out_of_bounds(self):
        from face_manager import FaceManager
        fm = FaceManager()
        self.assertEqual(fm.timestamp(-1), 0.0)
        self.assertEqual(fm.timestamp(0), 0.0)

    def test_recognize_no_face(self):
        from face_manager import FaceManager
        fm = FaceManager()
        black = np.zeros((200, 200, 3), dtype=np.uint8)
        names, all_locs, unknown_locs = fm.recognize(black)
        self.assertEqual(names, [])
        self.assertEqual(all_locs, [])
        self.assertEqual(unknown_locs, [])

    def test_save_and_load_persistence(self):
        from face_manager import FaceManager
        fm = FaceManager()
        fake_enc = np.random.rand(128).astype(np.float64)
        fm._encodings = [fake_enc]
        fm._names = ["Alice"]
        fm._timestamps = [1234567890.0]
        fm._thumbnails = [np.zeros((10, 10, 3), dtype=np.uint8)]
        fm._dirty = True
        fm._save()

        fm2 = FaceManager()
        self.assertTrue(fm2.has_faces)
        self.assertEqual(fm2.count, 1)
        self.assertEqual(fm2.names(), ["Alice"])
        self.assertEqual(fm2.timestamp(0), 1234567890.0)
        thumb = fm2.thumbnail(0)
        self.assertIsNotNone(thumb)

    def test_recognize_no_enrolled_faces(self):
        from face_manager import FaceManager
        fm = FaceManager()
        black = np.zeros((400, 400, 3), dtype=np.uint8)
        names, all_locs, unknown_locs = fm.recognize(black)
        self.assertIsInstance(names, list)
        self.assertIsInstance(all_locs, list)
        self.assertIsInstance(unknown_locs, list)

    def test_delete_sequence(self):
        from face_manager import FaceManager
        fm = FaceManager()
        fake_enc = np.random.rand(128).astype(np.float64)
        fm._encodings = [fake_enc.copy(), fake_enc.copy()]
        fm._names = ["Alice", "Bob"]
        fm._timestamps = [time.time(), time.time()]
        fm._thumbnails = [
            np.zeros((10, 10, 3), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.uint8),
        ]
        fm._dirty = True
        fm._save()

        self.assertEqual(fm.count, 2)
        self.assertTrue(fm.delete_by_index(0))
        self.assertEqual(fm.count, 1)
        self.assertEqual(fm.names(), ["Bob"])

    def test_delete_by_name_case_insensitive(self):
        from face_manager import FaceManager
        fm = FaceManager()
        fake_enc = np.random.rand(128).astype(np.float64)
        fm._encodings = [fake_enc]
        fm._names = ["Alice"]
        fm._timestamps = [time.time()]
        fm._thumbnails = [np.zeros((10, 10, 3), dtype=np.uint8)]
        fm._dirty = True
        fm._save()
        self.assertEqual(fm.delete_by_name("ALICE"), 1)
        self.assertEqual(fm.count, 0)


class TestMainHelpers(unittest.TestCase):
    """Test functions from main.py."""

    def test_check_dependencies_all_present(self):
        from main import check_dependencies
        self.assertTrue(check_dependencies())

    def test_project_dir_on_path(self):
        from main import PROJECT_DIR as PD
        self.assertTrue(os.path.isdir(PD))
        self.assertTrue(os.path.isfile(os.path.join(PD, "main.py")))

    def test_prevent_sleep(self):
        from main import prevent_sleep
        cleanup = prevent_sleep()
        self.assertTrue(callable(cleanup))
        try:
            cleanup()
        except Exception as e:
            self.fail(f"cleanup() raised {e}")


class TestCv2ToRgb(unittest.TestCase):
    def test_none_frame_returns_zeros(self):
        from face_manager import cv2_to_rgb
        result = cv2_to_rgb(None)
        self.assertEqual(result.shape, (1, 1, 3))
        self.assertEqual(result.sum(), 0)

    def test_bgr_to_rgb_conversion(self):
        from face_manager import cv2_to_rgb
        bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255
        rgb = cv2_to_rgb(bgr)
        self.assertEqual(rgb[0, 0, 0], 255)
        self.assertEqual(rgb[0, 0, 2], 0)


class TestFaceArea(unittest.TestCase):
    def test_area(self):
        from face_manager import _face_area
        self.assertEqual(_face_area((10, 100, 60, 20)), 50 * 80)
        self.assertEqual(_face_area((5, 10, 5, 10)), 0)


class TestMonitorEngine(unittest.TestCase):
    def setUp(self):
        from face_manager import FaceManager
        from monitor_engine import MonitorEngine
        self._fm = FaceManager()
        self._engine = MonitorEngine(self._fm)

    def test_initial_state_idle(self):
        self.assertEqual(self._engine.state, "idle")

    def test_initial_not_recording(self):
        self.assertFalse(self._engine.is_recording)
        self.assertEqual(self._engine.recording_path, "")

    def test_alert_countdown_zero(self):
        self.assertEqual(self._engine.alert_countdown, 0.0)

    def test_get_frame_returns_none_when_idle(self):
        self.assertIsNone(self._engine.get_frame(timeout=0.01))

    def test_stop_when_idle_safe(self):
        try:
            self._engine.stop()
        except Exception as e:
            self.fail(f"stop() raised {e}")

    def test_manual_recording_controls_idle(self):
        self.assertEqual(self._engine.manual_start_recording(), "")
        self._engine.manual_stop_recording()

    def test_callbacks_default_none(self):
        self.assertIsNone(self._engine.on_state_change)
        self.assertIsNone(self._engine.on_recording_start)
        self.assertIsNone(self._engine.on_recording_stop)

    def test_camera_not_found_raises(self):
        with patch('cv2.VideoCapture') as mock_vc:
            instance = MagicMock()
            instance.isOpened.return_value = False
            mock_vc.side_effect = [instance] * 12
            with self.assertRaises(RuntimeError):
                self._engine.start()


class TestIconGeneration(unittest.TestCase):
    def test_generate_camera_icon(self):
        from gui_app import generate_camera_icon
        from PIL import Image
        icon = generate_camera_icon(256)
        self.assertIsInstance(icon, Image.Image)
        self.assertEqual(icon.mode, "RGBA")
        self.assertEqual(icon.size, (256, 256))

    def test_icon_different_sizes(self):
        from gui_app import generate_camera_icon
        for size in [64, 128, 256]:
            icon = generate_camera_icon(size)
            self.assertEqual(icon.size, (size, size))

    def test_icon_has_transparency(self):
        """The icon background should be transparent (alpha=0 at corners)."""
        from gui_app import generate_camera_icon
        icon = generate_camera_icon(256)
        # Top-left corner should be transparent
        r, g, b, a = icon.getpixel((4, 4))
        self.assertEqual(a, 0, "Icon corners should be transparent")

    def test_ensure_icons_creates_files(self):
        import config
        from gui_app import ensure_icons
        # Remove existing
        for p in [config.ICON_FILE, config.ICON_PNG]:
            if os.path.exists(p):
                os.remove(p)
        path = ensure_icons()
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(config.ICON_PNG))
        if config.IS_WINDOWS:
            self.assertTrue(os.path.exists(config.ICON_FILE))


class TestRoundedRect(unittest.TestCase):
    def test_draw_rounded_rect(self):
        from gui_app import _draw_rounded_rect
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        try:
            _draw_rounded_rect(draw, [20, 20, 180, 160], 15, (100, 100, 100, 255))
        except Exception as e:
            self.fail(f"_draw_rounded_rect raised {e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
