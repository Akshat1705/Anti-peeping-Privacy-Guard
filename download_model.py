"""Download the on-device models used by PrivacyGuard AI.

* MediaPipe Face Landmarker  - face landmarks, head direction, gaze
* OpenCV YuNet               - face detection for registration / recognition
* OpenCV SFace               - turns a face into a 128-number template
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    filename: str
    min_bytes: int


MODELS = (
    ModelFile(
        "MediaPipe Face Landmarker",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task",
        "face_landmarker.task",
        1_000_000,
    ),
    ModelFile(
        "OpenCV YuNet face detector",
        f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "face_detection_yunet_2023mar.onnx",
        100_000,
    ),
    ModelFile(
        "OpenCV SFace face recogniser",
        f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "face_recognition_sface_2021dec.onnx",
        10_000_000,
    ),
)


def download(model: ModelFile) -> bool:
    target = MODELS_DIR / model.filename
    if target.exists() and target.stat().st_size >= model.min_bytes:
        print(f"{model.name}: already available ({target.name})")
        return True

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(
        model.url, headers={"User-Agent": "PrivacyGuardAI/1.0"}
    )

    print(f"Downloading {model.name}...")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            total = int(response.headers.get("Content-Length", "0"))
            done = 0
            with temporary.open("wb") as output:
                while chunk := response.read(1024 * 256):
                    output.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        print(
                            f"\r  {done * 100 / total:5.1f}% "
                            f"({done / (1024 * 1024):.1f} MB)",
                            end="",
                            flush=True,
                        )
        print()
        if temporary.stat().st_size < model.min_bytes:
            raise RuntimeError("Downloaded file is unexpectedly small")
        temporary.replace(target)
        print(f"  saved to {target}")
        return True
    except (urllib.error.URLError, OSError, RuntimeError) as error:
        print(f"\n{model.name} download failed: {error}", file=sys.stderr)
        if temporary.exists():
            temporary.unlink()
        return False


def main() -> int:
    results = [download(model) for model in MODELS]
    if not all(results):
        print(
            "Some models failed to download. Check your internet connection "
            "and run this file again.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
