"""정면 웹캠으로 거북목을 얼마나 감지할 수 있는지 카메라 원리로 계산한다.

핀홀 카메라 모델: 화면에 보이는 크기 = 실제 크기 × 초점거리 / 카메라와의 거리
어깨는 그대로 두고 머리(귀)만 카메라 쪽으로 d cm 나오면
    얼굴 폭/어깨 폭 비율 변화 = D / (D - d) - 1      (D: 어깨와 카메라 사이 거리)
처럼 커진다. 이 비율 변화가 판정 허용 폭(기본 8%)을 넘는 d를 구해
"정면 모드가 감지할 수 있는 최소 변화"를 보여 준다.

실행: python tools/simulate_geometry.py --out docs/images/geometry.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from posture.config import Settings  # noqa: E402


def face_change(d_cm: np.ndarray, dist_cm: float) -> np.ndarray:
    return dist_cm / (dist_cm - d_cm) - 1


def min_detectable(dist_cm: float, tol: float) -> float:
    """face_change(d) = tol 이 되는 d."""
    return dist_cm * tol / (1 + tol)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="그래프 PNG 저장 경로")
    args = parser.parse_args()

    tol = Settings().front_face_tol
    dists = (45, 60, 75)
    print(f"판정 허용 폭(얼굴 비율): {tol * 100:.0f}%")
    print("카메라 거리 | 감지 가능한 최소 머리 내밀기")
    for D in dists:
        print(f"   {D:>3} cm   | {min_detectable(D, tol):.1f} cm")
    d = np.linspace(0, 10, 101)
    print("\n머리 내밀기 | " + " | ".join(f"{D}cm 거리" for D in dists))
    for x in (1, 2, 3, 4, 5, 6, 8, 10):
        print(f"   {x:>2} cm    | " + " | ".join(f"{face_change(np.array(x), D) * 100:+6.1f}%" for D in dists))

    if args.out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from posture.report import GRID, INK, INK_2, SURFACE, _korean_font

        font = _korean_font()
        if font:
            plt.rcParams["font.family"] = font
        plt.rcParams["axes.unicode_minus"] = False
        colors = ("#2a78d6", "#eb6834", "#1baf7a")
        fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
        fig.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)
        for D, c in zip(dists, colors):
            y = face_change(d, D) * 100
            ax.plot(d, y, color=c, linewidth=2)
            ax.text(d[-1] + 0.15, y[-1], f"{D}cm", color=INK, va="center", fontsize=9)
        ax.axhline(tol * 100, color=INK_2, linewidth=1, linestyle="--")
        ax.text(0.1, tol * 100 + 0.6, f"판정 기준 +{tol * 100:.0f}%" if font else f"threshold +{tol*100:.0f}%",
                color=INK_2, fontsize=9)
        ax.set_xlabel("머리가 앞으로 나온 거리 (cm)" if font else "head forward (cm)", color=INK_2)
        ax.set_ylabel("얼굴 폭/어깨 폭 비율 변화 (%)" if font else "face/shoulder ratio change (%)", color=INK_2)
        ax.set_title("정면 카메라: 가까울수록 작은 변화도 잡힌다" if font else "Front camera sensitivity",
                     loc="left", color=INK, fontsize=12)
        ax.set_xlim(0, 11)
        ax.set_ylim(0, 30)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        fig.tight_layout()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, facecolor=SURFACE)
        print(f"\n그래프 저장: {args.out}")


if __name__ == "__main__":
    main()
