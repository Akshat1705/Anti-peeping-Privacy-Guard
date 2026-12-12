"""Webcam helper shared by the protection screen and the enrolment screen."""

from __future__ import annotations

import sys

import cv2

from .config import AppConfig


def open_camera(config: AppConfig) -> cv2.VideoCapture:
    """Open the configured webcam, preferring DirectShow on Windows."""

    camera: cv2.VideoCapture | None = None
    if sys.platform.startswith("win"):
        camera = cv2.VideoCapture(config.camera_index, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = None
    if camera is None:
        camera = cv2.VideoCapture(config.camera_index)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera index {config.camera_index}")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera
