"""Tests for face matching that need no camera and no model files.

A tiny fake detector/recogniser stands in for OpenCV YuNet/SFace. A "face" is a
textured gray square; its gray level is its identity, and the fake recogniser
turns that identity into a unit vector. Different identities are orthogonal
(similarity 0), the same identity is identical (similarity 1).
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from privacyguard.auth import EMBEDDING_SIZE
from privacyguard.identity import (
    FaceIdentity,
    IdentityFace,
    OwnerMatch,
    OwnerResolver,
    best_match,
    box_iou,
    normalize,
    pick_primary,
)

WIDTH, HEIGHT = 640, 480


def level(identity: int) -> int:
    return 40 * identity + 20


def make_frame(faces: list[tuple[int, int, int, int]], textured: bool = True) -> np.ndarray:
    """Black canvas with one square per (identity, x, y, size)."""

    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    rng = np.random.default_rng(0)
    for identity, x, y, size in faces:
        patch = np.full((size, size), level(identity), dtype=np.int16)
        if textured:
            patch += rng.integers(-30, 31, size=(size, size))
        frame[y : y + size, x : x + size] = np.clip(patch, 1, 255)[..., None]
    return frame


class FakeDetector:
    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802
        self.size = size

    def detect(self, image: np.ndarray):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(
            (gray > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        rows = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            rows.append([x, y, w, h] + [0.0] * 10 + [0.99])
        return (1, np.array(rows, dtype=np.float32)) if rows else (0, None)


class FakeRecognizer:
    def alignCrop(self, image: np.ndarray, row: np.ndarray) -> np.ndarray:  # noqa: N802
        x, y, w, h = (int(v) for v in row[:4])
        return image[y : y + h, x : x + w]

    def feature(self, crop: np.ndarray) -> np.ndarray:
        identity = int(round((float(crop.mean()) - 20) / 40))
        vector = np.zeros((1, EMBEDDING_SIZE), dtype=np.float32)
        vector[0, identity] = 1.0
        return vector


class CountingIdentity(FaceIdentity):
    """FaceIdentity that counts how often the (slow) recogniser runs."""

    def __init__(self) -> None:
        super().__init__(FakeDetector(), FakeRecognizer())
        self.runs = 0

    def extract(self, bgr: np.ndarray):
        self.runs += 1
        return super().extract(bgr)


def box_of(x: int, y: int, size: int) -> tuple[float, float, float, float]:
    """A MediaPipe-style normalised box, slightly larger than the face."""

    pad = size * 0.1
    return (
        (x - pad) / WIDTH,
        (y - pad) / HEIGHT,
        (x + size + pad) / WIDTH,
        (y + size + pad) / HEIGHT,
    )


def template(identity: int) -> np.ndarray:
    vector = np.zeros((1, EMBEDDING_SIZE), dtype=np.float32)
    vector[0, identity] = 1.0
    return vector


class VectorMathTests(unittest.TestCase):
    def test_normalize_gives_unit_length(self) -> None:
        self.assertAlmostEqual(float(np.linalg.norm(normalize(np.array([3.0, 4.0])))), 1.0)

    def test_best_match_uses_the_closest_template(self) -> None:
        enrolled = np.vstack([template(1), template(2)])
        self.assertAlmostEqual(best_match(template(2)[0], enrolled), 1.0)
        self.assertAlmostEqual(best_match(template(3)[0], enrolled), 0.0)

    def test_best_match_with_no_templates(self) -> None:
        self.assertEqual(best_match(template(1)[0], np.zeros((0, EMBEDDING_SIZE))), -1.0)

    def test_box_iou(self) -> None:
        self.assertAlmostEqual(box_iou((0, 0, 1, 1), (0, 0, 1, 1)), 1.0)
        self.assertAlmostEqual(box_iou((0, 0, 0.4, 0.4), (0.6, 0.6, 1, 1)), 0.0)

    def test_pick_primary_takes_the_best_owner_only(self) -> None:
        matches = [
            OwnerMatch(0.2, False),
            OwnerMatch(0.5, True),
            OwnerMatch(0.9, True),
            OwnerMatch(None, False),
        ]
        self.assertEqual(pick_primary(matches), 2)
        self.assertIsNone(pick_primary([OwnerMatch(0.1, False), OwnerMatch(None, False)]))
        self.assertIsNone(pick_primary([]))


class SampleCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.identity = FaceIdentity(FakeDetector(), FakeRecognizer())

    def test_good_sample_is_accepted(self) -> None:
        result = self.identity.check_sample(make_frame([(1, 200, 100, 200)]))
        self.assertTrue(result.ok, result.message)
        self.assertIsNotNone(result.face)

    def test_no_face(self) -> None:
        result = self.identity.check_sample(make_frame([]))
        self.assertFalse(result.ok)
        self.assertIn("No face", result.message)

    def test_two_faces_rejected(self) -> None:
        result = self.identity.check_sample(
            make_frame([(1, 50, 100, 150), (2, 350, 100, 150)])
        )
        self.assertFalse(result.ok)
        self.assertIn("More than one", result.message)

    def test_small_face_rejected(self) -> None:
        result = self.identity.check_sample(make_frame([(1, 200, 100, 50)]))
        self.assertFalse(result.ok)
        self.assertIn("too small", result.message)

    def test_blurry_face_rejected(self) -> None:
        result = self.identity.check_sample(make_frame([(1, 200, 100, 200)], textured=False))
        self.assertFalse(result.ok)
        self.assertIn("blurry", result.message)

    def test_face_cut_off_by_the_edge_rejected(self) -> None:
        result = self.identity.check_sample(make_frame([(1, 500, 100, 140)]))
        self.assertTrue(result.ok)  # fully inside: 500 + 140 = 640
        frame = make_frame([(1, 0, 0, 200)])
        detector = FakeDetector()
        original = detector.detect

        def shifted(image):  # pretend the detector reports a box hanging off the left
            ok, rows = original(image)
            rows[:, 0] -= 120
            return ok, rows

        detector.detect = shifted  # type: ignore[method-assign]
        cut = FaceIdentity(detector, FakeRecognizer()).check_sample(frame)
        self.assertFalse(cut.ok)
        self.assertIn("cut off", cut.message)

    def test_large_images_are_scaled_down_but_still_work(self) -> None:
        big = cv2.resize(make_frame([(1, 200, 100, 200)]), (2560, 1920))
        result = self.identity.check_sample(big)
        self.assertTrue(result.ok, result.message)


class OwnerResolverTests(unittest.TestCase):
    def make(self, interval: float = 0.4) -> tuple[OwnerResolver, CountingIdentity]:
        identity = CountingIdentity()
        resolver = OwnerResolver(
            identity, template(1), threshold=0.363, check_interval_seconds=interval
        )
        return resolver, identity

    def test_owner_is_recognised_and_stranger_is_not(self) -> None:
        resolver, _ = self.make()
        frame = make_frame([(1, 100, 150, 140), (2, 400, 150, 140)])
        matches = resolver.resolve(frame, [box_of(100, 150, 140), box_of(400, 150, 140)], 0.0)

        self.assertTrue(matches[0].is_owner)
        self.assertAlmostEqual(matches[0].score or 0.0, 1.0)
        self.assertFalse(matches[1].is_owner)
        self.assertEqual(pick_primary(matches), 0)

    def test_only_a_stranger_means_no_primary_user(self) -> None:
        resolver, _ = self.make()
        frame = make_frame([(2, 250, 150, 140)])
        matches = resolver.resolve(frame, [box_of(250, 150, 140)], 0.0)
        self.assertIsNone(pick_primary(matches))

    def test_recognition_is_rate_limited_for_known_faces(self) -> None:
        resolver, identity = self.make(interval=0.4)
        frame = make_frame([(1, 250, 150, 140)])
        box = box_of(250, 150, 140)

        for step in range(10):  # 10 frames over 0.45 s
            resolver.resolve(frame, [box], step * 0.05)
        self.assertEqual(identity.runs, 2)  # first frame, then once the interval passed

    def test_a_new_face_is_checked_immediately(self) -> None:
        resolver, identity = self.make(interval=5.0)
        one = make_frame([(1, 100, 150, 140)])
        resolver.resolve(one, [box_of(100, 150, 140)], 0.0)
        self.assertEqual(identity.runs, 1)

        two = make_frame([(1, 100, 150, 140), (2, 400, 150, 140)])
        matches = resolver.resolve(
            two, [box_of(100, 150, 140), box_of(400, 150, 140)], 0.3
        )
        self.assertEqual(identity.runs, 2)
        self.assertTrue(matches[0].is_owner)
        self.assertFalse(matches[1].is_owner)

    def test_new_face_checks_cannot_run_faster_than_the_minimum_gap(self) -> None:
        resolver, identity = self.make(interval=5.0)
        frame = make_frame([(1, 100, 150, 140)])
        resolver.resolve(frame, [box_of(100, 150, 140)], 0.0)
        two = make_frame([(1, 100, 150, 140), (2, 400, 150, 140)])
        matches = resolver.resolve(
            two, [box_of(100, 150, 140), box_of(400, 150, 140)], 0.05
        )
        self.assertEqual(identity.runs, 1)
        self.assertIsNone(matches[1].score)  # unchecked faces never count as owner
        self.assertFalse(matches[1].is_owner)

    def test_owner_is_followed_while_moving_between_checks(self) -> None:
        resolver, identity = self.make(interval=5.0)
        frame = make_frame([(1, 100, 150, 140)])
        resolver.resolve(frame, [box_of(100, 150, 140)], 0.0)

        moved = resolver.resolve(frame, [box_of(130, 160, 140)], 0.1)
        self.assertTrue(moved[0].is_owner)
        self.assertEqual(identity.runs, 1)

    def test_brief_recogniser_miss_keeps_the_owner_for_a_short_time(self) -> None:
        resolver, _ = self.make(interval=0.2)
        resolver.resolve(make_frame([(1, 250, 150, 140)]), [box_of(250, 150, 140)], 0.0)

        # Recogniser sees nothing (head turned) but MediaPipe still tracks a face.
        blank = make_frame([])
        held = resolver.resolve(blank, [box_of(250, 150, 140)], 1.0)
        self.assertTrue(held[0].is_owner)

        expired = resolver.resolve(blank, [box_of(250, 150, 140)], 5.0)
        self.assertFalse(expired[0].is_owner)
        self.assertIsNone(expired[0].score)

    def test_swapping_in_a_stranger_is_caught_at_the_next_check(self) -> None:
        resolver, _ = self.make(interval=0.4)
        box = box_of(250, 150, 140)
        resolver.resolve(make_frame([(1, 250, 150, 140)]), [box], 0.0)

        swapped = resolver.resolve(make_frame([(2, 250, 150, 140)]), [box], 0.5)
        self.assertFalse(swapped[0].is_owner)

    def test_no_faces_clears_state(self) -> None:
        resolver, identity = self.make()
        self.assertEqual(resolver.resolve(make_frame([]), [], 0.0), [])
        self.assertEqual(identity.runs, 0)

    def test_requires_a_template(self) -> None:
        with self.assertRaises(ValueError):
            OwnerResolver(CountingIdentity(), np.zeros((0, EMBEDDING_SIZE)))


if __name__ == "__main__":
    unittest.main()


class ScriptedIdentity(FaceIdentity):
    """Returns one face per call whose similarity to template(0) is scripted."""

    def __init__(self, scores: list[float], det_score: float = 0.99, width_px: float = 140.0):
        super().__init__(FakeDetector(), FakeRecognizer())
        self.scores = list(scores)
        self.det_score = det_score
        self.width_px = width_px

    def extract(self, bgr: np.ndarray):
        score = self.scores.pop(0)
        vector = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        vector[0] = score
        vector[1] = (1.0 - score * score) ** 0.5
        return [
            IdentityFace(
                box=box_of(250, 150, 140),
                det_score=self.det_score,
                width_px=self.width_px,
                embedding=vector,
            )
        ]


class SmoothingTests(unittest.TestCase):
    def run_scores(self, scores: list[float], **kwargs) -> list:
        identity = ScriptedIdentity(scores, **kwargs)
        resolver = OwnerResolver(identity, template(0), threshold=0.363, check_interval_seconds=0.4)
        frame = make_frame([(1, 250, 150, 140)])
        box = box_of(250, 150, 140)
        return [resolver.resolve(frame, [box], 0.5 * step)[0] for step in range(len(scores))]

    def test_one_bad_frame_does_not_drop_the_owner(self) -> None:
        results = self.run_scores([0.6, 0.6, 0.6, 0.30, 0.6, 0.6])
        self.assertTrue(all(match.is_owner for match in results))

    def test_borderline_owner_is_kept_but_a_borderline_newcomer_is_not(self) -> None:
        kept = self.run_scores([0.6, 0.6, 0.6, 0.33, 0.33, 0.33, 0.33])
        self.assertTrue(all(match.is_owner for match in kept))
        newcomer = self.run_scores([0.33, 0.33, 0.33])
        self.assertFalse(any(match.is_owner for match in newcomer))

    def test_sustained_low_scores_do_drop_the_owner(self) -> None:
        results = self.run_scores([0.6, 0.6, 0.25, 0.25, 0.25, 0.25])
        self.assertFalse(results[-1].is_owner)

    def test_a_clear_mismatch_counts_immediately(self) -> None:
        results = self.run_scores([0.6, 0.6, 0.6, 0.05])
        self.assertTrue(results[2].is_owner)
        self.assertFalse(results[3].is_owner)

    def test_weak_or_small_faces_are_not_used_for_recognition(self) -> None:
        weak = self.run_scores([0.9, 0.9], det_score=0.5)
        self.assertFalse(any(match.is_owner for match in weak))
        small = self.run_scores([0.9, 0.9], width_px=30.0)
        self.assertFalse(any(match.is_owner for match in small))
