"""MediaPipe Pose Landmarker 래퍼.

- 기본: MediaPipe Tasks API + 구글 공식 모델 파일(.task)을 처음 실행할 때 자동 다운로드
- 예비: 모델을 받을 수 없고 구버전 MediaPipe(0.10.x)가 설치되어 있으면
        패키지에 들어 있는 레거시 Pose 솔루션을 사용 (인터넷 불필요)
"""

from __future__ import annotations

import atexit
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_URLS = {
    variant: (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task"
    )
    for variant in ("lite", "full", "heavy")
}
DEFAULT_MODEL_DIR = Path(
    os.environ.get("POSE_MODEL_DIR", Path(__file__).resolve().parent.parent / "models")
)


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Landmark:
    """정규화 좌표(0~1)와 보이는 정도."""

    x: float
    y: float
    z: float
    visibility: float


def model_path(variant: str = "full") -> Path:
    return DEFAULT_MODEL_DIR / f"pose_landmarker_{variant}.task"


def ensure_model(variant: str = "full") -> Path:
    """모델 파일 경로를 돌려준다. 없으면 공식 주소에서 내려받는다."""
    override = os.environ.get("POSE_MODEL_PATH")
    if override:
        path = Path(override)
        if not path.exists():
            raise ModelUnavailable(f"POSE_MODEL_PATH 파일이 없습니다: {path}")
        return path

    if variant not in MODEL_URLS:
        raise ValueError(f"모델 종류는 lite/full/heavy 중 하나여야 합니다: {variant}")
    path = model_path(variant)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".download")
    try:
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.replace(path)
    except Exception as exc:  # 네트워크 차단, 방화벽 등
        tmp.unlink(missing_ok=True)
        raise ModelUnavailable(
            "포즈 모델을 내려받지 못했습니다. 인터넷 연결을 확인하거나 아래 주소의 파일을 "
            f"{path} 에 직접 저장하세요.\n{MODEL_URLS[variant]}\n원인: {exc}"
        ) from exc
    return path


class PoseEstimator:
    """이미지 한 장에서 사람 1명의 관절 33개를 찾는다."""

    def __init__(self, variant: str = "full"):
        self._lock = threading.Lock()
        self._task = None
        self._legacy = None
        self.backend = ""
        try:
            self._init_tasks(ensure_model(variant))
        except Exception as exc:
            if not self._init_legacy():
                raise RuntimeError(f"포즈 추정기를 시작할 수 없습니다: {exc}") from exc
        atexit.register(self.close)

    def _init_tasks(self, path: Path) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
        )
        self._task = vision.PoseLandmarker.create_from_options(options)
        self.backend = f"tasks:{path.name}"

    def _init_legacy(self) -> bool:
        import mediapipe as mp

        solutions = getattr(mp, "solutions", None)
        if solutions is None:
            return False
        self._legacy = solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.backend = "legacy:mp.solutions.pose"
        return True

    def detect(self, rgb: np.ndarray) -> list[Landmark] | None:
        """RGB uint8 이미지를 받아 랜드마크 33개(없으면 None)를 돌려준다."""
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        with self._lock:
            if self._task is not None:
                import mediapipe as mp

                result = self._task.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not result.pose_landmarks:
                    return None
                raw = result.pose_landmarks[0]
            elif self._legacy is not None:
                result = self._legacy.process(rgb)
                if result.pose_landmarks is None:
                    return None
                raw = result.pose_landmarks.landmark
            else:
                raise RuntimeError("포즈 추정기가 이미 종료되었습니다.")
        return [
            Landmark(
                float(p.x),
                float(p.y),
                float(p.z),
                1.0 if getattr(p, "visibility", None) is None else float(p.visibility),
            )
            for p in raw
        ]

    def close(self) -> None:
        with self._lock:
            if self._task is not None:
                self._task.close()
                self._task = None
            if self._legacy is not None:
                self._legacy.close()
                self._legacy = None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="포즈 모델 파일을 미리 내려받습니다.")
    parser.add_argument("--variant", default="full", choices=sorted(MODEL_URLS))
    args = parser.parse_args()
    print(ensure_model(args.variant))
