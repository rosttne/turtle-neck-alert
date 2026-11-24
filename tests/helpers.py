"""테스트용 가짜 랜드마크 생성기."""

from posture.config import (
    LEFT_EAR,
    LEFT_EYE,
    LEFT_EYE_OUTER,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_EYE,
    RIGHT_EYE_OUTER,
    RIGHT_SHOULDER,
)
from posture.pose import Landmark

W, H = 640, 480


def blank(vis: float = 0.99) -> list[Landmark]:
    return [Landmark(0.5, 0.5, 0.0, vis) for _ in range(33)]


def front(face_w=0.16, neck_h=0.25, shoulder_w=0.40, nose_dx=0.0, eye_vis=0.99) -> list[Landmark]:
    """정면 자세. face_w=눈꼬리 사이 거리, neck_h=어깨-눈 높이 차 (화면 폭/높이 비율)."""
    lms = blank()
    cx, sh_y = 0.5, 0.75
    lms[LEFT_SHOULDER] = Landmark(cx + shoulder_w / 2, sh_y, 0, 0.99)
    lms[RIGHT_SHOULDER] = Landmark(cx - shoulder_w / 2, sh_y, 0, 0.99)
    eye_y = sh_y - neck_h
    lms[LEFT_EYE_OUTER] = Landmark(cx + face_w / 2, eye_y, 0, eye_vis)
    lms[RIGHT_EYE_OUTER] = Landmark(cx - face_w / 2, eye_y, 0, eye_vis)
    lms[LEFT_EYE] = Landmark(cx + face_w / 3, eye_y, 0, eye_vis)
    lms[RIGHT_EYE] = Landmark(cx - face_w / 3, eye_y, 0, eye_vis)
    lms[NOSE] = Landmark(cx + nose_dx, eye_y + 0.04, 0, 0.99)
    return lms


def side(forward_px=0.0, up_px=120.0, facing=1) -> list[Landmark]:
    """측면 자세(왼쪽 몸이 카메라를 향함). forward_px: 귀가 어깨보다 앞으로 나온 픽셀."""
    lms = blank(0.1)
    sx, sy = 320, 360
    ex, ey = sx + facing * forward_px, sy - up_px
    lms[LEFT_SHOULDER] = Landmark(sx / W, sy / H, 0, 0.99)
    lms[LEFT_EAR] = Landmark(ex / W, ey / H, 0, 0.99)
    lms[NOSE] = Landmark((ex + facing * 40) / W, (ey + 10) / H, 0, 0.99)
    return lms
