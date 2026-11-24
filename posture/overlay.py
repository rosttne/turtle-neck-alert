"""OpenCV로 영상 위에 관절·판정 결과를 그린다.

OpenCV 글꼴은 한글을 지원하지 않으므로 영상 위에는 영문/숫자만 쓰고
한글 안내는 화면 오른쪽 상태 패널(HTML)에 표시한다.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import FRONT
from .metrics import Features

COLORS = {  # RGB
    "good": (46, 160, 90),
    "warning": (240, 170, 30),
    "alert": (220, 60, 60),
    "unknown": (150, 150, 150),
    "calibrating": (60, 120, 220),
    "check": (60, 120, 220),
}
LABELS = {
    "good": "GOOD",
    "warning": "FORWARD HEAD",
    "alert": "FIX YOUR POSTURE!",
    "unknown": "NOT DETECTED",
    "calibrating": "CALIBRATING",
    "check": "CAMERA CHECK",
}


def _pt(p: tuple[float, float]) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def draw(rgb: np.ndarray, features: Features, state: str, line: str = "",
         progress: float | None = None) -> np.ndarray:
    img = rgb.copy()
    color = COLORS.get(state, COLORS["unknown"])
    p = features.points
    thick = max(2, img.shape[1] // 240)

    if features.mode == FRONT and "l_sh" in p:
        cv2.line(img, _pt(p["l_sh"]), _pt(p["r_sh"]), (230, 230, 230), thick)
        cv2.line(img, _pt(p["l_eye"]), _pt(p["r_eye"]), (230, 230, 230), thick)
        cv2.line(img, _pt(p["sh_mid"]), _pt(p["eye_mid"]), color, thick + 1)
        for k in ("l_eye", "r_eye", "l_sh", "r_sh"):
            cv2.circle(img, _pt(p[k]), thick + 3, color, -1)
    elif "sh" in p:
        sh, ear = _pt(p["sh"]), _pt(p["ear"])
        cv2.line(img, sh, (sh[0] + 60 * (1 if p["nose"][0] >= p["ear"][0] else -1), sh[1]), (230, 230, 230), thick)
        cv2.line(img, sh, ear, color, thick + 1)
        for q in (sh, ear):
            cv2.circle(img, q, thick + 3, color, -1)

    # 하단 상태 띠 (위쪽은 화면 이름표·버튼에 가려지므로 아래에 둔다)
    h, w = img.shape[:2]
    bar = 8 if progress is not None else 0
    band = max(30, h // 13)
    y0 = h - band - bar
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y0), (w, h - bar), color, -1)
    img = cv2.addWeighted(overlay, 0.8, img, 0.2, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    label = LABELS.get(state, state.upper())
    scale = band / 46
    (lw, lh), _ = cv2.getTextSize(label, font, scale, max(1, int(scale * 2)))
    base_y = y0 + (band + lh) // 2
    cv2.putText(img, label, (10, base_y), font, scale, (255, 255, 255), max(1, int(scale * 2)), cv2.LINE_AA)
    if line:
        small = scale * 0.75
        room = w - lw - 30
        (tw, _), _ = cv2.getTextSize(line, font, small, 1)
        if tw > room:  # 공간이 부족하면 글자를 줄인다
            small *= max(room, 40) / tw
            (tw, _), _ = cv2.getTextSize(line, font, small, 1)
        cv2.putText(img, line, (w - tw - 10, base_y), font, small, (255, 255, 255), max(1, int(small * 2)),
                    cv2.LINE_AA)
    if progress is not None:
        cv2.rectangle(img, (0, h - bar), (w, h), (60, 60, 60), -1)
        cv2.rectangle(img, (0, h - bar), (int(w * min(max(progress, 0.0), 1.0)), h), color, -1)
    return img
