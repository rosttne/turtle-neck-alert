"""원본 기능 재현: MediaPipe Pose Landmarker 공식 사용법 그대로 실행하기.

팀이 만든 판정 로직 없이 MediaPipe만으로
  ① 관절 33개 좌표를 출력하고
  ② 뼈대를 그린 사진을 저장한다.
"원본 오픈소스가 우리 환경(Linux)에서 실제로 동작하는가"를 확인하는 단계다.

실행 예
    python tools/reproduce_mediapipe.py photo.jpg
    python tools/reproduce_mediapipe.py my_photo.jpg --out results/reproduce
결과: results/reproduce/ 에 뼈대 사진(.jpg), 좌표 표(.csv), 실행 기록(.md)
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from posture.pose import ensure_model  # noqa: E402  (모델 파일 위치만 빌려 씀)

NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]


def connections() -> list[tuple[int, int]]:
    conns = getattr(vision, "PoseLandmarksConnections", None)
    if conns is not None:
        return [(c.start, c.end) for c in conns.POSE_LANDMARKS]
    return list(mp.solutions.pose.POSE_CONNECTIONS)  # 구버전


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    parser.add_argument("--out", type=Path, default=Path("results/reproduce"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = ensure_model(args.variant)
    # ---- MediaPipe 공식 문서의 Python 사용 순서 그대로 ----
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    log = [
        "# MediaPipe Pose Landmarker 원본 재현 기록",
        "",
        f"- 실행 시각: {datetime.now():%Y-%m-%d %H:%M}",
        f"- OS: {platform.platform()}",
        f"- Python {platform.python_version()} · mediapipe {mp.__version__} · OpenCV {cv2.__version__}",
        f"- 모델: {model.name}",
        "",
        "| 사진 | 사람 수 | 처리 시간 | 결과 |",
        "|---|---|---|---|",
    ]
    for path in args.images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"읽을 수 없는 파일: {path}")
            continue
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        result = landmarker.detect(image)
        ms = (time.perf_counter() - t0) * 1000
        n = len(result.pose_landmarks)
        out_img = args.out / f"{path.stem}_landmarks.jpg"
        out_csv = args.out / f"{path.stem}_landmarks.csv"
        if n:
            lms = result.pose_landmarks[0]
            h, w = bgr.shape[:2]
            pts = [(int(p.x * w), int(p.y * h)) for p in lms]
            for a, b in connections():
                cv2.line(bgr, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)
            for i, p in enumerate(pts):
                cv2.circle(bgr, p, 4, (0, 0, 255) if i in (3, 6, 7, 8, 11, 12) else (0, 200, 0), -1)
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow(["index", "name", "x", "y", "z", "visibility"])
                for i, p in enumerate(lms):
                    wr.writerow([i, NAMES[i], f"{p.x:.4f}", f"{p.y:.4f}", f"{p.z:.4f}", f"{(p.visibility or 0):.3f}"])
            print(f"{path.name}: 관절 {len(lms)}개 검출, {ms:.0f} ms")
            for i in (0, 3, 6, 7, 8, 11, 12):
                p = lms[i]
                print(f"  {i:2d} {NAMES[i]:16s} x={p.x:.3f} y={p.y:.3f} z={p.z:+.3f} vis={(p.visibility or 0):.2f}")
        cv2.imwrite(str(out_img), bgr)
        log.append(f"| {path.name} | {n} | {ms:.0f} ms | `{out_img.name}`, `{out_csv.name}` |")
    landmarker.close()
    log += ["", "빨간 점: 이 프로젝트가 판정에 쓰는 점 (눈꼬리 3·6, 귀 7·8, 어깨 11·12)", ""]
    (args.out / "reproduce_log.md").write_text("\n".join(log), encoding="utf-8")
    print(f"\n기록 저장: {args.out / 'reproduce_log.md'}")


if __name__ == "__main__":
    main()
