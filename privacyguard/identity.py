"""Face enrolment and primary-user recognition (OpenCV YuNet + SFace).

MediaPipe (see detector.py) still measures head direction and gaze. This module
answers a different question: *who* is the face? It turns each face into a
128-number template with OpenCV's SFace model and compares it with the
templates saved when the user registered.

Everything runs on this computer. Photos are used only in memory to compute
templates and are never written to disk.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# SFace cosine-similarity threshold recommended by the OpenCV documentation.
DEFAULT_MATCH_THRESHOLD = 0.363

MAX_IMAGE_WIDTH = 1280
MIN_DETECTION_SCORE = 0.85
MIN_FACE_WIDTH_PX = 80
MIN_SHARPNESS = 20.0
MIN_VISIBLE_FRACTION = 0.9

# How long a recognised face keeps its result if the recogniser briefly misses it.
HOLD_SECONDS = 3.0
# Minimum time between two recognition runs, even when a new face appears.
MIN_RUN_GAP_SECONDS = 0.15
# Each face keeps its last few recognition scores and the median decides, so one
# bad frame (blur, head turn, blink) cannot flip the result by itself.
SCORE_WINDOW = 5
# A face that was the owner stays the owner until its smoothed score drops this
# far below the threshold (stops flicker around the borderline).
RELEASE_MARGIN = 0.07
# A reading this far below the threshold is clearly someone else, so the
# history is dropped and it counts at once.
CLEAR_MISMATCH_MARGIN = 0.15
# Faces that are small or weakly detected give noisy templates: not trusted.
MIN_RECOGNITION_DET_SCORE = 0.80
MIN_RECOGNITION_FACE_PX = 60.0


# ----------------------------------------------------------------- vector maths


def normalize(vector: np.ndarray) -> np.ndarray:
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 1e-9 else flat


def best_match(embedding: np.ndarray, enrolled: np.ndarray) -> float:
    """Highest cosine similarity between ``embedding`` and any enrolled template."""

    if enrolled.size == 0:
        return -1.0
    query = normalize(embedding)
    templates = np.vstack([normalize(row) for row in enrolled])
    return float(np.max(templates @ query))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


# ------------------------------------------------------------------ data types


@dataclass(frozen=True)
class IdentityFace:
    """One face found by the detector, with its template."""

    box: tuple[float, float, float, float]  # normalised x1, y1, x2, y2
    det_score: float
    width_px: float
    embedding: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class SampleResult:
    """Outcome of checking one enrolment photo."""

    ok: bool
    message: str
    face: IdentityFace | None = None


@dataclass(frozen=True)
class OwnerMatch:
    """Recognition result for one face box."""

    score: float | None  # None = could not be checked yet
    is_owner: bool


def pick_primary(matches: Sequence[OwnerMatch]) -> int | None:
    """Index of the best-matching owner face, or None if nobody matches."""

    best_index: int | None = None
    best_score = -math.inf
    for index, match in enumerate(matches):
        if match.is_owner and match.score is not None and match.score > best_score:
            best_index, best_score = index, match.score
    return best_index


# ------------------------------------------------------------ OpenCV wrapper


class FaceIdentity:
    """YuNet face detector + SFace recogniser."""

    def __init__(self, detector: Any, recognizer: Any) -> None:
        self._detector = detector
        self._recognizer = recognizer

    @classmethod
    def from_files(cls, detector_path: Path, recognizer_path: Path) -> FaceIdentity:
        for path in (detector_path, recognizer_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Model not found at {path}. Run: python download_model.py"
                )
        if not hasattr(cv2, "FaceRecognizerSF") or not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "This OpenCV build has no FaceRecognizerSF. Install "
                "opencv-contrib-python (see requirements.txt)."
            )
        detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), 0.7, 0.3, 5000
        )
        recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        return cls(detector, recognizer)

    # ---------------------------------------------------------------- detection

    def extract(self, bgr: np.ndarray) -> list[IdentityFace]:
        """Detect every face in ``bgr`` and compute its template."""

        image = self._fit(bgr)
        rows = self._detect_rows(image)
        height, width = image.shape[:2]
        faces: list[IdentityFace] = []
        for row in rows:
            aligned = self._recognizer.alignCrop(image, row)
            embedding = normalize(self._recognizer.feature(aligned))
            x, y, w, h = (float(v) for v in row[:4])
            faces.append(
                IdentityFace(
                    box=(x / width, y / height, (x + w) / width, (y + h) / height),
                    det_score=float(row[-1]),
                    width_px=w,
                    embedding=embedding,
                )
            )
        return faces

    def detect_boxes(self, bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Fast detection only (no template), used for live camera guidance."""

        image = self._fit(bgr)
        height, width = image.shape[:2]
        return [
            (
                float(r[0]) / width,
                float(r[1]) / height,
                float(r[0] + r[2]) / width,
                float(r[1] + r[3]) / height,
            )
            for r in self._detect_rows(image)
        ]

    def check_sample(self, bgr: np.ndarray) -> SampleResult:
        """Check that a photo is usable as an enrolment sample."""

        image = self._fit(bgr)
        rows = self._detect_rows(image)
        if len(rows) == 0:
            return SampleResult(False, "No face found. Face the camera in good light.")
        if len(rows) > 1:
            return SampleResult(
                False, "More than one face in the picture. Only you should be visible."
            )

        row = rows[0]
        height, width = image.shape[:2]
        x, y, w, h = (float(v) for v in row[:4])

        if float(row[-1]) < MIN_DETECTION_SCORE:
            return SampleResult(False, "Face is not clear enough. Try better lighting.")
        if w < MIN_FACE_WIDTH_PX:
            return SampleResult(False, "Face is too small. Move closer or use a larger photo.")
        if self._visible_fraction(x, y, w, h, width, height) < MIN_VISIBLE_FRACTION:
            return SampleResult(False, "Your face is cut off. Keep it fully in the frame.")
        if self.sharpness(image, (x, y, w, h)) < MIN_SHARPNESS:
            return SampleResult(False, "Image is blurry. Hold still or use a sharper photo.")

        aligned = self._recognizer.alignCrop(image, row)
        face = IdentityFace(
            box=(x / width, y / height, (x + w) / width, (y + h) / height),
            det_score=float(row[-1]),
            width_px=w,
            embedding=normalize(self._recognizer.feature(aligned)),
        )
        return SampleResult(True, "Sample accepted", face)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def sharpness(
        image: np.ndarray, box_xywh: tuple[float, float, float, float]
    ) -> float:
        """Variance of the Laplacian over the face area (higher = sharper)."""

        height, width = image.shape[:2]
        x, y, w, h = box_xywh
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(width, int(x + w)), min(height, int(y + h))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _visible_fraction(
        x: float, y: float, w: float, h: float, width: int, height: int
    ) -> float:
        area = max(1e-6, w * h)
        ix = max(0.0, min(x + w, width) - max(x, 0.0))
        iy = max(0.0, min(y + h, height) - max(y, 0.0))
        return (ix * iy) / area

    @staticmethod
    def _fit(bgr: np.ndarray) -> np.ndarray:
        height, width = bgr.shape[:2]
        if width <= MAX_IMAGE_WIDTH:
            return bgr
        scale = MAX_IMAGE_WIDTH / width
        return cv2.resize(
            bgr, (MAX_IMAGE_WIDTH, int(height * scale)), interpolation=cv2.INTER_AREA
        )

    def _detect_rows(self, image: np.ndarray) -> list[np.ndarray]:
        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None:
            return []
        return [np.asarray(row, dtype=np.float32) for row in faces]


# ------------------------------------------------------- live owner recognition


@dataclass
class _Track:
    box: tuple[float, float, float, float]
    score: float | None
    confirmed_at: float
    history: tuple[float, ...] = ()
    is_owner: bool = False


class OwnerResolver:
    """Tell, frame by frame, which face boxes belong to the registered user.

    Recognition is the slow part, so it runs about every
    ``check_interval_seconds`` and immediately when an unfamiliar face box
    appears. In between, results follow each face box from frame to frame.
    """

    def __init__(
        self,
        identity: FaceIdentity,
        enrolled: np.ndarray,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        check_interval_seconds: float = 0.4,
    ) -> None:
        if enrolled.ndim != 2 or enrolled.shape[0] == 0:
            raise ValueError("At least one enrolled template is required")
        self.identity = identity
        self.enrolled = enrolled
        self.threshold = threshold
        self.check_interval_seconds = check_interval_seconds
        self._tracks: list[_Track] = []
        self._last_run = -math.inf

    def reset(self) -> None:
        self._tracks = []
        self._last_run = -math.inf

    def resolve(
        self,
        frame: np.ndarray,
        boxes: Sequence[tuple[float, float, float, float]],
        now: float,
    ) -> list[OwnerMatch]:
        """Return one :class:`OwnerMatch` per box (boxes are normalised)."""

        if not boxes:
            self._tracks = []
            return []

        pairing = self._pair(boxes)
        has_new_face = any(prior is None for prior in pairing)
        since_run = now - self._last_run
        due = since_run >= self.check_interval_seconds
        allowed = since_run >= MIN_RUN_GAP_SECONDS

        faces: list[IdentityFace] = []
        ran = False
        if (due or has_new_face) and allowed:
            faces = self.identity.extract(frame)
            self._last_run = now
            ran = True

        tracks: list[_Track] = []
        for box, prior in zip(boxes, pairing, strict=True):
            fresh = self._best_face(box, faces) if ran else None
            if fresh is not None and self._usable(fresh):
                tracks.append(self._with_reading(box, prior, fresh, now))
            elif (
                prior is not None
                and prior.score is not None
                and now - prior.confirmed_at <= HOLD_SECONDS
            ):
                tracks.append(
                    _Track(
                        box,
                        prior.score,
                        prior.confirmed_at,
                        prior.history,
                        prior.is_owner,
                    )
                )
            else:
                tracks.append(_Track(box, None, now))

        self._tracks = tracks
        return [
            OwnerMatch(
                score=track.score,
                is_owner=track.score is not None and track.is_owner,
            )
            for track in tracks
        ]

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _usable(face: IdentityFace) -> bool:
        return (
            face.det_score >= MIN_RECOGNITION_DET_SCORE
            and face.width_px >= MIN_RECOGNITION_FACE_PX
        )

    def _with_reading(
        self,
        box: tuple[float, float, float, float],
        prior: _Track | None,
        face: IdentityFace,
        now: float,
    ) -> _Track:
        reading = best_match(face.embedding, self.enrolled)
        history = prior.history if prior is not None else ()
        if reading < self.threshold - CLEAR_MISMATCH_MARGIN:
            history = ()
        history = (*history, reading)[-SCORE_WINDOW:]
        score = float(np.median(history))
        was_owner = prior is not None and prior.is_owner
        limit = self.threshold - (RELEASE_MARGIN if was_owner else 0.0)
        return _Track(box, score, now, history, score >= limit)

    def _pair(
        self, boxes: Sequence[tuple[float, float, float, float]]
    ) -> list[_Track | None]:
        """Greedily pair each new box with the nearest previous track."""

        candidates: list[tuple[float, int, int]] = []
        for i, box in enumerate(boxes):
            cx, cy = _center(box)
            for j, track in enumerate(self._tracks):
                tx, ty = _center(track.box)
                size = max(track.box[2] - track.box[0], track.box[3] - track.box[1])
                distance = math.hypot(cx - tx, cy - ty) / max(size, 1e-6)
                if distance < 0.75:
                    candidates.append((distance, i, j))
        candidates.sort()

        pairing: list[_Track | None] = [None] * len(boxes)
        used_tracks: set[int] = set()
        for _, i, j in candidates:
            if pairing[i] is None and j not in used_tracks:
                pairing[i] = self._tracks[j]
                used_tracks.add(j)
        return pairing

    @staticmethod
    def _best_face(
        box: tuple[float, float, float, float], faces: Sequence[IdentityFace]
    ) -> IdentityFace | None:
        """The recogniser face that overlaps a MediaPipe box the most."""

        best: IdentityFace | None = None
        best_iou = 0.0
        for face in faces:
            cx, cy = _center(face.box)
            if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
                continue
            iou = box_iou(box, face.box)
            if iou > best_iou:
                best, best_iou = face, iou
        return best
