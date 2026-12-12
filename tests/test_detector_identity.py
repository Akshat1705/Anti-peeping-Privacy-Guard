"""Detector + primary-user recognition working together, without camera or models.

MediaPipe's landmarker is replaced by a fake that returns faces at known
positions; the recogniser is the fake from test_identity.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None

from privacyguard.config import AppConfig
from privacyguard.identity import OwnerResolver
from tests.test_identity import CountingIdentity, box_of, make_frame, template

if mp is not None:
    from privacyguard.detector import AttentionDetector


@dataclass
class Point:
    x: float
    y: float
    z: float = 0.0


def facing_face(box: tuple[float, float, float, float]) -> list[Point]:
    """478 landmarks for a face looking straight at the camera inside ``box``."""

    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    width = x2 - x1
    points = [Point(cx, cy) for _ in range(478)]
    points[0] = Point(x1, y1)  # extremes define the bounding box
    points[2] = Point(x2, y2)
    points[1] = Point(cx, cy)  # nose tip
    points[33] = Point(cx - 0.20 * width, cy)  # eye corners, symmetric
    points[133] = Point(cx - 0.05 * width, cy)
    points[362] = Point(cx + 0.05 * width, cy)
    points[263] = Point(cx + 0.20 * width, cy)
    points[468] = Point(cx + 0.125 * width, cy)  # iris centred in each eye
    points[473] = Point(cx - 0.125 * width, cy)
    return points


class FakeLandmarker:
    def __init__(self) -> None:
        self.faces: list[list[Point]] = []

    def detect_for_video(self, image, timestamp_ms):  # noqa: ANN001
        return mock.Mock(face_landmarks=self.faces)

    def close(self) -> None:
        pass


@unittest.skipIf(mp is None, "mediapipe is not installed")
class DetectorIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.landmarker = FakeLandmarker()
        patcher = mock.patch.object(
            mp.tasks.vision.FaceLandmarker,
            "create_from_options",
            return_value=self.landmarker,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model = Path(directory.name) / "face_landmarker.task"
        self.model.write_bytes(b"x")

    def make(self, with_owner: bool = True) -> AttentionDetector:
        owner = (
            OwnerResolver(CountingIdentity(), template(1), check_interval_seconds=0.0)
            if with_owner
            else None
        )
        return AttentionDetector(self.model, AppConfig(), owner=owner, owner_name="asha")

    def analyze(self, detector: AttentionDetector, faces: list[tuple[int, int, int, int]]):
        self.landmarker.faces = [facing_face(box_of(x, y, size)) for _, x, y, size in faces]
        return detector.analyze(make_frame(faces))

    def test_owner_alone_is_primary_and_safe(self) -> None:
        analysis = self.analyze(self.make(), [(1, 250, 150, 140)])
        self.assertTrue(analysis.identity_mode)
        self.assertTrue(analysis.primary_present)
        self.assertTrue(analysis.faces[0].is_primary)
        self.assertFalse(analysis.peeping_risk)

    def test_stranger_next_to_owner_triggers_peeping_risk(self) -> None:
        analysis = self.analyze(self.make(), [(1, 100, 150, 140), (2, 400, 150, 140)])
        self.assertEqual([face.is_primary for face in analysis.faces], [True, False])
        self.assertTrue(analysis.peeping_risk)
        self.assertGreaterEqual(analysis.highest_extra_risk, 72)

    def test_stranger_who_is_most_central_is_not_primary(self) -> None:
        # The old rule would have picked the centred face. Recognition does not.
        analysis = self.analyze(self.make(), [(2, 250, 150, 140), (1, 20, 150, 140)])
        self.assertEqual([face.is_primary for face in analysis.faces], [False, True])

    def test_only_a_stranger_means_the_primary_user_is_absent(self) -> None:
        analysis = self.analyze(self.make(), [(2, 250, 150, 140)])
        self.assertFalse(analysis.primary_present)
        self.assertTrue(analysis.peeping_risk)

    def test_no_faces_with_registered_user_means_absent(self) -> None:
        analysis = self.analyze(self.make(), [])
        self.assertTrue(analysis.identity_mode)
        self.assertFalse(analysis.primary_present)

    def test_without_a_registered_user_the_old_centred_rule_is_used(self) -> None:
        analysis = self.analyze(self.make(with_owner=False), [(2, 250, 150, 140)])
        self.assertFalse(analysis.identity_mode)
        self.assertTrue(analysis.primary_present)
        self.assertTrue(analysis.faces[0].is_primary)

    def test_debug_labels_name_the_primary_user(self) -> None:
        detector = self.make()
        frame = make_frame([(1, 100, 150, 140), (2, 400, 150, 140)])
        self.landmarker.faces = [
            facing_face(box_of(100, 150, 140)),
            facing_face(box_of(400, 150, 140)),
        ]
        analysis = detector.analyze(frame)
        with mock.patch("privacyguard.detector.cv2.putText") as put_text:
            detector.draw_debug(frame, analysis)
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertTrue(labels[0].startswith("PRIMARY USER: asha"))
        self.assertTrue(labels[1].startswith("NOT PRIMARY USER"))


if __name__ == "__main__":
    unittest.main()
