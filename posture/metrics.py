"""관절 좌표 → 거북목 지표 계산 (이 프로젝트에서 팀이 직접 만든 핵심 로직 1).

정면 모드 (노트북 웹캠)
    정면 사진으로는 의학 기준인 목 각도(CVA)를 직접 잴 수 없다. 대신 고개가 앞으로
    나올 때 정면에서 함께 나타나는 두 가지 변화를 본다.
    - face_ratio = 양쪽 눈꼬리 사이 거리 / 어깨 폭
        고개만 카메라 쪽으로 다가오면 얼굴이 어깨보다 상대적으로 커진다.
    - neck_ratio = (어깨 중심 높이 - 두 눈 중심 높이) / 어깨 폭
        고개를 숙이거나 앞으로 떨구면 눈이 어깨 쪽으로 내려온다.
    두 값 모두 "어깨 폭"으로 나눈 비율이라 몸 전체가 카메라에 가까워지거나
    멀어져도 변하지 않는다. 그래서 사람마다 등록한 기준 자세와 비교한다.
    귀 대신 눈을 쓰는 이유: 귀는 머리카락에 가려지기 쉽고 MediaPipe 추정값도
    더 흔들렸다(같은 사진을 2px 옮겼을 때 변동 2.9% vs 눈꼬리 2.1%).

측면 모드 (옆에 둔 카메라)
    - angle = 어깨→귀 선이 수평선과 이루는 각도
        임상에서 쓰는 CVA(C7–귀 구슬 각도)와 같은 방식이지만 MediaPipe에는
        C7(목 뒤 뼈) 점이 없어 어깨 점으로 대신한다. 그래서 절댓값보다
        기준 자세 대비 감소량으로 판정한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import (
    FRONT,
    LEFT_EAR,
    LEFT_EYE,
    LEFT_EYE_OUTER,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_EYE_OUTER,
    RIGHT_SHOULDER,
    SIDE,
    Settings,
)
from .pose import Landmark


@dataclass
class Features:
    mode: str
    ok: bool
    values: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    points: dict[str, tuple[float, float]] = field(default_factory=dict)  # 화면 표시용(픽셀)


@dataclass
class Score:
    value: float                 # 1.0 이상이면 나쁜 자세 쪽
    detail: dict[str, float]     # 화면 표시용 변화량
    text: str                    # 한 줄 요약 (영문/숫자, 영상 위에 그림)


def _px(lm: Landmark, w: int, h: int) -> tuple[float, float]:
    return lm.x * w, lm.y * h


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def front_features(lms: list[Landmark] | None, w: int, h: int, s: Settings) -> Features:
    if lms is None:
        return Features(FRONT, False, reason="사람이 보이지 않아요")
    need = {"눈": (LEFT_EYE_OUTER, RIGHT_EYE_OUTER), "왼쪽 어깨": (LEFT_SHOULDER,), "오른쪽 어깨": (RIGHT_SHOULDER,)}
    hidden = [name for name, idx in need.items() if min(lms[i].visibility for i in idx) < s.min_visibility]
    if hidden:
        return Features(FRONT, False, reason=f"{', '.join(hidden)}가 잘 보이지 않아요")

    lo, ro = _px(lms[LEFT_EYE_OUTER], w, h), _px(lms[RIGHT_EYE_OUTER], w, h)
    eye_mid = _mid(_px(lms[LEFT_EYE], w, h), _px(lms[RIGHT_EYE], w, h))
    ls, rs = _px(lms[LEFT_SHOULDER], w, h), _px(lms[RIGHT_SHOULDER], w, h)
    nose = _px(lms[NOSE], w, h)
    sh_mid = _mid(ls, rs)
    shoulder_w = _dist(ls, rs)
    face_w = _dist(lo, ro)
    points = {"l_eye": lo, "r_eye": ro, "l_sh": ls, "r_sh": rs, "eye_mid": eye_mid, "sh_mid": sh_mid, "nose": nose}

    if shoulder_w < 20 or face_w < 5:
        return Features(FRONT, False, reason="카메라와 너무 멀어요", points=points)
    yaw = abs(nose[0] - eye_mid[0]) / face_w
    if yaw > s.max_yaw:
        return Features(FRONT, False, reason="고개를 옆으로 돌리고 있어요", points=points)

    values = {
        "face_ratio": face_w / shoulder_w,
        "neck_ratio": (sh_mid[1] - eye_mid[1]) / shoulder_w,
        "shoulder_w": shoulder_w,
        "shoulder_w_rel": shoulder_w / w,
    }
    return Features(FRONT, True, values, points=points)


def side_features(lms: list[Landmark] | None, w: int, h: int, s: Settings) -> Features:
    if lms is None:
        return Features(SIDE, False, reason="사람이 보이지 않아요")
    left_vis = min(lms[LEFT_EAR].visibility, lms[LEFT_SHOULDER].visibility)
    right_vis = min(lms[RIGHT_EAR].visibility, lms[RIGHT_SHOULDER].visibility)
    ear_i, sh_i, vis = (LEFT_EAR, LEFT_SHOULDER, left_vis) if left_vis >= right_vis else (RIGHT_EAR, RIGHT_SHOULDER, right_vis)
    if vis < s.min_visibility:
        return Features(SIDE, False, reason="옆모습의 귀와 어깨가 잘 보이지 않아요")

    ear, sh = _px(lms[ear_i], w, h), _px(lms[sh_i], w, h)
    nose = _px(lms[NOSE], w, h)
    points = {"ear": ear, "sh": sh, "nose": nose}
    facing = 1.0 if nose[0] >= ear[0] else -1.0      # 얼굴이 향한 쪽이 '앞'
    forward = (ear[0] - sh[0]) * facing               # 귀가 어깨보다 앞으로 나온 거리
    up = sh[1] - ear[1]                               # 귀가 어깨보다 위에 있는 거리
    if math.hypot(forward, up) < 10:
        return Features(SIDE, False, reason="카메라와 너무 멀어요", points=points)
    angle = math.degrees(math.atan2(up, forward))     # 귀가 어깨 바로 위면 90°, 앞으로 나올수록 작아짐
    values = {"angle": angle, "neck_len": math.hypot(forward, up), "shoulder_w_rel": 0.0}
    return Features(SIDE, True, values, points=points)


def compute_features(lms: list[Landmark] | None, mode: str, w: int, h: int, s: Settings) -> Features:
    if mode == FRONT:
        return front_features(lms, w, h, s)
    if mode == SIDE:
        return side_features(lms, w, h, s)
    raise ValueError(f"알 수 없는 카메라 모드: {mode}")


def posture_score(values: dict[str, float], baseline: dict[str, float], mode: str, s: Settings) -> Score:
    """기준 자세와 비교한 거북목 점수. 1.0이면 허용 폭에 도달."""
    k = s.tol_scale()
    if mode == FRONT:
        d_face = (values["face_ratio"] - baseline["face_ratio"]) / baseline["face_ratio"]
        d_neck = (baseline["neck_ratio"] - values["neck_ratio"]) / abs(baseline["neck_ratio"])
        value = max(d_face / (s.front_face_tol * k), d_neck / (s.front_neck_tol * k))
        face_pct, neck_pct = round(d_face * 100), round(-d_neck * 100)
        return Score(
            value,
            {"face_change": d_face * 100, "neck_change": -d_neck * 100},
            f"face {face_pct + 0:+d}%  neck {neck_pct + 0:+d}%",
        )
    if mode == SIDE:
        drop = baseline["angle"] - values["angle"]
        value = drop / (s.side_angle_tol * k)
        return Score(value, {"angle": values["angle"], "angle_drop": drop},
                     f"neck {values['angle']:.0f} deg (base {baseline['angle']:.0f})")
    raise ValueError(mode)
