"""속도 측정: 노트북에서 실시간으로 돌릴 수 있는가.

- MediaPipe 관절 추정만 걸리는 시간
- 우리 전체 처리(관절 추정 + 지표 계산 + 판정 + 화면 그리기) 시간
- 초당 5장 처리할 때 CPU 한 코어를 얼마나 쓰는지 추정

실행 예
    python tools/benchmark.py photo.jpg
    python tools/benchmark.py photo.jpg --variants lite full
결과: results/benchmark.md
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from posture.config import FRONT, Settings  # noqa: E402
from posture.pose import PoseEstimator  # noqa: E402
from posture.session import Session, resize_to  # noqa: E402
from posture.storage import Storage  # noqa: E402

FPS = 5


def timed(fn, n: int) -> list[float]:
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--variants", nargs="+", default=["full"], choices=["lite", "full", "heavy"])
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.md"))
    args = parser.parse_args()

    rgb = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
    rgb = resize_to(rgb, Settings().max_width)
    lines = [
        "# 처리 속도 측정",
        "",
        f"- 실행 시각: {datetime.now():%Y-%m-%d %H:%M}",
        f"- 환경: {platform.platform()} · CPU {os.cpu_count()}개 · Python {platform.python_version()}",
        f"- 입력: {args.image.name} ({rgb.shape[1]}×{rgb.shape[0]}), 반복 {args.runs}회 (앞 5회 제외)",
        "",
        "| 모델 | 관절 추정만 (중앙값) | 전체 처리 (중앙값) | 초당 5장 처리 시 CPU 1코어 사용률 | 이론상 최대 처리 속도 |",
        "|---|---|---|---|---|",
    ]
    for variant in args.variants:
        try:
            est = PoseEstimator(variant)
        except RuntimeError as exc:
            lines.append(f"| {variant} | 모델 없음: {str(exc).splitlines()[0]} | | | |")
            continue
        timed(lambda: est.detect(rgb), 5)
        detect_ms = statistics.median(timed(lambda: est.detect(rgb), args.runs))
        with tempfile.TemporaryDirectory() as tmp:
            sess = Session(est, Storage(Path(tmp) / "b.db"))
            sess.select("bench", FRONT)
            t = [0.0]

            def step():
                t[0] += 0.2
                sess.process(rgb, t[0])

            timed(step, 5)
            total_ms = statistics.median(timed(step, args.runs))
            sess.db.close()
        est.close()
        cpu = total_ms * FPS / 1000 * 100
        lines.append(f"| {variant} ({est.backend}) | {detect_ms:.0f} ms | {total_ms:.0f} ms | 약 {cpu:.0f}% | 초당 {1000 / total_ms:.0f}장 |")
        print(lines[-1])

    lines += ["", "실시간 판정에는 초당 5장이면 충분하다 (30초 규칙 기준). 노트북마다 결과가 다르니 팀원 PC에서도 측정해 표에 추가한다.", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
