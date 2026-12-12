"""Configuration loading and validation for PrivacyGuard AI."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """All user-adjustable settings used by the application."""

    camera_index: int = 0
    max_faces: int = 4
    detection_interval_ms: int = 80
    peeping_trigger_seconds: float = 0.8
    no_face_trigger_seconds: float = 1.5
    safe_release_seconds: float = 1.5
    emergency_pause_seconds: float = 10.0
    protect_when_no_face: bool = True
    risk_threshold: float = 72.0
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    camera_width: int = 1280
    camera_height: int = 720
    model_path: str = "models/face_landmarker.task"
    face_detector_model_path: str = "models/face_detection_yunet_2023mar.onnx"
    face_recognizer_model_path: str = "models/face_recognition_sface_2021dec.onnx"
    database_path: str = "data/privacyguard.db"
    identity_match_threshold: float = 0.363
    identity_check_interval_ms: int = 400
    min_enroll_samples: int = 5

    @classmethod
    def load(cls, path: Path) -> AppConfig:
        """Load settings from JSON, falling back to defaults for missing keys."""

        if not path.exists():
            return cls()

        with path.open("r", encoding="utf-8") as file:
            raw = json.load(file)

        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Unknown config setting(s): {', '.join(unknown)}")

        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        """Raise ValueError when a setting would make the app unsafe or unusable."""

        if self.camera_index < 0:
            raise ValueError("camera_index must be 0 or greater")
        if not 2 <= self.max_faces <= 10:
            raise ValueError("max_faces must be between 2 and 10")
        if not 30 <= self.detection_interval_ms <= 1000:
            raise ValueError("detection_interval_ms must be between 30 and 1000")
        if self.peeping_trigger_seconds <= 0:
            raise ValueError("peeping_trigger_seconds must be greater than 0")
        if self.no_face_trigger_seconds <= 0:
            raise ValueError("no_face_trigger_seconds must be greater than 0")
        if self.safe_release_seconds <= 0:
            raise ValueError("safe_release_seconds must be greater than 0")
        if self.emergency_pause_seconds <= 0:
            raise ValueError("emergency_pause_seconds must be greater than 0")
        if not 0 <= self.risk_threshold <= 100:
            raise ValueError("risk_threshold must be between 0 and 100")
        if not 0.1 <= self.identity_match_threshold <= 0.9:
            raise ValueError("identity_match_threshold must be between 0.1 and 0.9")
        if not 100 <= self.identity_check_interval_ms <= 5000:
            raise ValueError("identity_check_interval_ms must be between 100 and 5000")
        if not 1 <= self.min_enroll_samples <= 10:
            raise ValueError("min_enroll_samples must be between 1 and 10")
        for name, value in (
            ("min_detection_confidence", self.min_detection_confidence),
            ("min_presence_confidence", self.min_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
