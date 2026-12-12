"""MediaPipe face, head-direction, and approximate gaze analysis."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from .config import AppConfig
from .identity import OwnerResolver, pick_primary

# MediaPipe Face Landmarker indices.
NOSE_TIP = 1
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER = 473


@dataclass(frozen=True)
class FaceObservation:
    """Measurements derived from one detected face."""

    box: tuple[float, float, float, float]
    center: tuple[float, float]
    area: float
    head_score: float
    gaze_score: float
    risk_score: float
    is_primary: bool = False
    match_score: float | None = None


@dataclass(frozen=True)
class FrameAnalysis:
    """All observations and the final risk decision for one frame."""

    faces: tuple[FaceObservation, ...]
    peeping_risk: bool
    highest_extra_risk: float
    # True when faces are matched against a registered user instead of using
    # the "most centred face" rule.
    identity_mode: bool = False

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def primary_present(self) -> bool:
        """Whether the primary user is in view.

        Without a registered user, any visible face counts. With one, only a
        face recognised as that user counts.
        """

        if self.identity_mode:
            return any(face.is_primary for face in self.faces)
        return self.face_count > 0


class AttentionDetector:
    """Run MediaPipe Face Landmarker and evaluate possible shoulder surfing."""

    def __init__(
        self,
        model_path: Path,
        config: AppConfig,
        owner: OwnerResolver | None = None,
        owner_name: str = "",
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python download_model.py"
            )

        self.config = config
        self.owner = owner
        self.owner_name = owner_name
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=config.max_faces,
            min_face_detection_confidence=config.min_detection_confidence,
            min_face_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def close(self) -> None:
        self._landmarker.close()

    def analyze(self, bgr_frame: np.ndarray) -> FrameAnalysis:
        """Analyze one BGR OpenCV frame."""

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = time.monotonic_ns() // 1_000_000
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        observations = [self._observe_face(points) for points in result.face_landmarks]

        identity_mode = self.owner is not None
        if not observations:
            if self.owner is not None:
                self.owner.resolve(bgr_frame, [], time.monotonic())
            return FrameAnalysis((), False, 0.0, identity_mode)

        if self.owner is not None:
            matches = self.owner.resolve(
                bgr_frame, [face.box for face in observations], time.monotonic()
            )
            primary_index = pick_primary(matches)
            observations = [
                replace(face, match_score=match.score)
                for face, match in zip(observations, matches, strict=True)
            ]
        else:
            primary_index = self._choose_primary(observations)

        observations = [
            replace(face, is_primary=(index == primary_index))
            for index, face in enumerate(observations)
        ]

        extra_risks = [face.risk_score for face in observations if not face.is_primary]
        highest_risk = max(extra_risks, default=0.0)
        peeping = highest_risk >= self.config.risk_threshold

        return FrameAnalysis(tuple(observations), peeping, highest_risk, identity_mode)

    def draw_debug(self, frame: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
        """Draw face boxes and risk information on a copy of the frame."""

        output = frame.copy()
        height, width = output.shape[:2]

        for face in analysis.faces:
            x1, y1, x2, y2 = face.box
            pt1 = (int(x1 * width), int(y1 * height))
            pt2 = (int(x2 * width), int(y2 * height))

            match = "" if face.match_score is None else f"  match {face.match_score:.2f}"
            if face.is_primary:
                color = (66, 196, 121)
                who = f": {self.owner_name}" if self.owner_name else ""
                label = f"PRIMARY USER{who}{match}"
            elif analysis.identity_mode and face.risk_score >= self.config.risk_threshold:
                color = (70, 70, 240)
                label = f"NOT PRIMARY USER{match}  RISK {face.risk_score:.0f}"
            elif analysis.identity_mode:
                color = (40, 190, 235)
                label = f"NOT PRIMARY USER{match}  RISK {face.risk_score:.0f}"
            elif face.risk_score >= self.config.risk_threshold:
                color = (70, 70, 240)
                label = f"EXTRA VIEWER  RISK {face.risk_score:.0f}"
            else:
                color = (40, 190, 235)
                label = f"EXTRA FACE  RISK {face.risk_score:.0f}"

            cv2.rectangle(output, pt1, pt2, color, 3)
            text_y = max(28, pt1[1] - 10)
            cv2.putText(
                output,
                label,
                (pt1[0], text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
                cv2.LINE_AA,
            )

        return output

    def _observe_face(self, landmarks: Sequence[Any]) -> FaceObservation:
        xs = [self._clip(point.x) for point in landmarks]
        ys = [self._clip(point.y) for point in landmarks]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        area = max(0.0, (x2 - x1) * (y2 - y1))
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

        head_score = self._head_facing_score(landmarks)
        gaze_score = self._gaze_score(landmarks)

        # An extra visible face starts at 55. A head and eyes oriented toward
        # the camera raise the score. This is an attention heuristic, not proof
        # that a person actually read the screen.
        risk_score = min(100.0, 55.0 + (30.0 * head_score) + (15.0 * gaze_score))

        return FaceObservation(
            box=(x1, y1, x2, y2),
            center=center,
            area=area,
            head_score=head_score,
            gaze_score=gaze_score,
            risk_score=risk_score,
        )

    @staticmethod
    def _choose_primary(faces: Sequence[FaceObservation]) -> int:
        """Choose the most central, relatively large face as the primary user."""

        def primary_rank(face: FaceObservation) -> float:
            center_distance = math.dist(face.center, (0.5, 0.5)) / math.sqrt(0.5)
            area_bonus = min(1.0, face.area / 0.20)
            return (0.75 * center_distance) - (0.25 * area_bonus)

        return min(range(len(faces)), key=lambda index: primary_rank(faces[index]))

    @staticmethod
    def _head_facing_score(landmarks: Sequence[Any]) -> float:
        left_outer = landmarks[LEFT_EYE_OUTER]
        left_inner = landmarks[LEFT_EYE_INNER]
        right_inner = landmarks[RIGHT_EYE_INNER]
        right_outer = landmarks[RIGHT_EYE_OUTER]
        nose = landmarks[NOSE_TIP]

        eye_mid_x = (left_outer.x + right_outer.x) / 2.0
        interocular = max(1e-6, abs(right_outer.x - left_outer.x))
        nose_offset = abs(nose.x - eye_mid_x) / interocular
        centered_score = max(0.0, 1.0 - (nose_offset / 0.50))

        left_width = abs(left_inner.x - left_outer.x)
        right_width = abs(right_outer.x - right_inner.x)
        symmetry = min(left_width, right_width) / max(left_width, right_width, 1e-6)

        return AttentionDetector._clip((0.70 * centered_score) + (0.30 * symmetry))

    @staticmethod
    def _gaze_score(landmarks: Sequence[Any]) -> float:
        if len(landmarks) <= LEFT_IRIS_CENTER:
            return 0.5

        right_ratio = AttentionDetector._iris_horizontal_ratio(
            landmarks[RIGHT_IRIS_CENTER],
            landmarks[RIGHT_EYE_INNER],
            landmarks[RIGHT_EYE_OUTER],
        )
        left_ratio = AttentionDetector._iris_horizontal_ratio(
            landmarks[LEFT_IRIS_CENTER],
            landmarks[LEFT_EYE_OUTER],
            landmarks[LEFT_EYE_INNER],
        )

        average_deviation = (abs(right_ratio - 0.5) + abs(left_ratio - 0.5)) / 2.0
        return AttentionDetector._clip(1.0 - (average_deviation / 0.45))

    @staticmethod
    def _iris_horizontal_ratio(iris: Any, corner_a: Any, corner_b: Any) -> float:
        left = min(corner_a.x, corner_b.x)
        right = max(corner_a.x, corner_b.x)
        return AttentionDetector._clip((iris.x - left) / max(1e-6, right - left))

    @staticmethod
    def _clip(value: float) -> float:
        return min(1.0, max(0.0, float(value)))
