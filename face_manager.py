"""
Face Manager — enrollment, storage, recognition, and deletion of faces.

Uses OpenCV Haar cascade for detection + LBPH for recognition.
Fast on CPU — no dlib required.
"""

import os
import pickle
import sys
import time
from typing import List, Tuple, Optional

import cv2
import numpy as np

from config import DB_FILE, LBPH_THRESHOLD, BASE_DIR

# Normalised face size for LBPH training / prediction
_FACE_SIZE = (100, 100)

# Haar cascade — look in EXE dir first (PyInstaller), then project dir, then OpenCV
def _find_cascade() -> str:
    candidates = []
    if getattr(sys, 'frozen', False):
        candidates.append(os.path.join(sys._MEIPASS, "haarcascade_frontalface_default.xml"))
    candidates.append(os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml"))
    candidates.append(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[-1]

_CASCADE_PATH = _find_cascade()


def _get_cascade() -> cv2.CascadeClassifier:
    if not hasattr(_get_cascade, "_cache"):
        _get_cascade._cache = cv2.CascadeClassifier(_CASCADE_PATH)
    return _get_cascade._cache


def _prepare_face(face_bgr: np.ndarray) -> np.ndarray:
    """
    Normalise a face crop for LBPH: resize → gray → equalize histogram.
    Returns a 100×100 uint8 grayscale image.
    """
    if face_bgr.size == 0:
        return np.zeros(_FACE_SIZE, dtype=np.uint8)
    resized = cv2.resize(face_bgr, _FACE_SIZE)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)


class FaceManager:
    """Stores and queries known-face data via OpenCV LBPH."""

    def __init__(self) -> None:
        self._names: List[str] = []
        self._timestamps: List[float] = []
        self._thumbnails: List[np.ndarray] = []        # raw BGR crops for UI
        self._training_faces: List[List[np.ndarray]] = []  # normalised grayscale

        self._label_to_name: dict = {}
        self._name_to_label: dict = {}
        self._next_label: int = 0

        self._recognizer: Optional[cv2.face.LBPHFaceRecognizer] = None
        self._load()

    # ---- persistence ---------------------------------------------------

    def _load(self) -> None:
        if not os.path.exists(DB_FILE):
            return
        try:
            with open(DB_FILE, "rb") as fh:
                data = pickle.load(fh)
            self._names = data.get("names", [])
            self._timestamps = data.get("timestamps", [])
            self._thumbnails = data.get("thumbnails", [])
            self._training_faces = data.get("training_faces", data.get("training_images", []))
            self._label_to_name = data.get("label_to_name", {})
            self._name_to_label = data.get("name_to_label", {})
            self._next_label = data.get("next_label", 0)
            if self._training_faces:
                self._rebuild_recognizer()
        except Exception as exc:
            print(f"[FaceManager] Failed to load database: {exc}")

    def _save(self) -> None:
        data = {
            "names": self._names,
            "timestamps": self._timestamps,
            "thumbnails": self._thumbnails,
            "training_faces": self._training_faces,
            "label_to_name": self._label_to_name,
            "name_to_label": self._name_to_label,
            "next_label": self._next_label,
        }
        try:
            with open(DB_FILE, "wb") as fh:
                pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            print(f"[FaceManager] Failed to save database: {exc}")

    def _rebuild_recognizer(self) -> None:
        """Train a fresh LBPH recogniser on all stored normalised faces."""
        if not self._training_faces:
            self._recognizer = None
            return
        recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=2, neighbors=8, grid_x=8, grid_y=8,
        )
        faces_flat, labels_flat = [], []
        for idx, face_list in enumerate(self._training_faces):
            label = self._name_to_label.get(self._names[idx], idx)
            for f in face_list:
                faces_flat.append(f)
                labels_flat.append(label)
        if faces_flat:
            recognizer.train(faces_flat, np.array(labels_flat, dtype=np.int32))
            self._recognizer = recognizer

    # ---- public API ----------------------------------------------------

    @property
    def count(self) -> int:
        return len(self._names)

    @property
    def has_faces(self) -> bool:
        return len(self._names) > 0

    def names(self) -> List[str]:
        return list(self._names)

    def thumbnail(self, index: int) -> Optional[np.ndarray]:
        if 0 <= index < len(self._thumbnails):
            return self._thumbnails[index]
        return None

    def timestamp(self, index: int) -> float:
        if 0 <= index < len(self._timestamps):
            return self._timestamps[index]
        return 0.0

    # ---- enroll --------------------------------------------------------

    def enroll(self, frame: np.ndarray, name: str) -> bool:
        """Single-frame enrollment (kept for compatibility)."""
        return self.enroll_multi([frame], name)

    def enroll_multi(self, frames: List[np.ndarray], name: str) -> bool:
        """
        Enroll a person from multiple frames.  Each frame is scanned for a
        face; every found face is normalised and stored as a training sample.
        At least one face must be detected across all frames.
        """
        name = name.strip()
        if name in self._names:
            return False

        all_variants: List[np.ndarray] = []
        best_thumb = None

        for frame in frames:
            if frame is None:
                continue
            locs = self._detect_faces(frame)
            if not locs:
                continue
            # Largest face
            locs.sort(key=lambda r: r[2] * r[3], reverse=True)
            x, y, w, h = locs[0]
            face_crop = self._crop_with_margin(frame, x, y, w, h)
            normalised = _prepare_face(face_crop)
            all_variants.append(normalised)
            # Also store a few augmentations from each real sample
            all_variants.extend(self._augment(normalised))
            if best_thumb is None:
                best_thumb = frame[y:y + h, x:x + w].copy()

        if not all_variants:
            return False  # no face found in any frame

        # Cap at 200 variants total to keep training fast
        if len(all_variants) > 200:
            all_variants = all_variants[:200]

        self._names.append(name)
        self._timestamps.append(time.time())
        self._thumbnails.append(best_thumb if best_thumb is not None else
                                np.zeros((10, 10, 3), dtype=np.uint8))
        self._training_faces.append(all_variants)

        label = self._next_label
        self._next_label += 1
        self._label_to_name[label] = name
        self._name_to_label[name] = label

        self._rebuild_recognizer()
        self._save()
        return True

    # ---- recognize -----------------------------------------------------

    def recognize(
        self, frame: np.ndarray
    ) -> Tuple[List[str], List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """
        Find and identify all faces. Returns (names, all_rects, unknown_rects).
        Each rect is (top, right, bottom, left).
        """
        locs = self._detect_faces(frame)
        if not locs:
            return [], [], []

        all_rects = [(y, x + w, y + h, x) for (x, y, w, h) in locs]

        if not self._training_faces or self._recognizer is None:
            return (["陌生人"] * len(locs), all_rects, all_rects)

        names: List[str] = []
        unknown: List[Tuple[int, int, int, int]] = []

        for i, (x, y, w, h) in enumerate(locs):
            face_crop = self._crop_with_margin(frame, x, y, w, h)
            normalised = _prepare_face(face_crop)
            label, confidence = self._recognizer.predict(normalised)

            # LBPH: lower confidence = better match
            if confidence <= LBPH_THRESHOLD:
                pname = self._label_to_name.get(label)
                if pname is None or pname not in self._names:
                    pname = "陌生人"
                names.append(pname)
            else:
                names.append("陌生人")

            if names[-1] == "陌生人":
                unknown.append(all_rects[i])

        return names, all_rects, unknown

    # ---- delete --------------------------------------------------------

    def delete_by_index(self, index: int) -> bool:
        if 0 <= index < len(self._names):
            name = self._names[index]
            self._name_to_label.pop(name, None)
            # Rebuild label map (labels are 0..n-1)
            self._label_to_name = {v: k for k, v in self._name_to_label.items()}
            del self._names[index]
            del self._timestamps[index]
            del self._thumbnails[index]
            del self._training_faces[index]
            self._rebuild_recognizer()
            self._save()
            return True
        return False

    def delete_by_name(self, name: str) -> int:
        name_key = name.strip().lower()
        indices = [i for i, n in enumerate(self._names) if n.lower() == name_key]
        for i in reversed(indices):
            self.delete_by_index(i)
        return len(indices)

    # ---- face detection (Haar) -----------------------------------------

    @staticmethod
    def _detect_faces(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        cascade = _get_cascade()
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(int(v) for v in f) for f in faces]

    @staticmethod
    def _crop_with_margin(frame, x, y, w, h, margin=0.15):
        """Crop face region with extra margin for LBPH context."""
        h_frame, w_frame = frame.shape[:2]
        dx = int(w * margin)
        dy = int(h * margin)
        x1 = max(0, x - dx)
        y1 = max(0, y - dy)
        x2 = min(w_frame, x + w + dx)
        y2 = min(h_frame, y + h + dy)
        return frame[y1:y2, x1:x2]

    # ---- augmentation --------------------------------------------------

    @staticmethod
    def _augment(normalised_face: np.ndarray) -> List[np.ndarray]:
        """
        Generate training variants from a single normalised face.
        Input is already 100×100 grayscale equalised.
        """
        variants = [normalised_face.copy()]

        # Horizontal flip
        variants.append(cv2.flip(normalised_face, 1))

        # Brightness ±
        for alpha in [0.75, 1.25]:
            bright = cv2.convertScaleAbs(normalised_face, alpha=alpha, beta=0)
            variants.append(bright)

        # Slight rotation
        h, w = normalised_face.shape[:2]
        cx, cy = w // 2, h // 2
        for angle in [-10, 10, -5, 5]:
            m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            rotated = cv2.warpAffine(normalised_face, m, (w, h),
                                     borderMode=cv2.BORDER_REPLICATE)
            variants.append(rotated)

        # Gaussian blur (simulates slight defocus)
        variants.append(cv2.GaussianBlur(normalised_face, (3, 3), 0))

        return variants


# ======================================================================
# Helpers
# ======================================================================

def cv2_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB."""
    if frame is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
