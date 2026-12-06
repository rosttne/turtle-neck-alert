import pytest

from posture.config import FRONT, Settings
from posture.metrics import compute_features, posture_score
from tests.helpers import H, W, front

S = Settings()


def feats(lms, mode):
    return compute_features(lms, mode, W, H, S)


def test_front_ratios_are_distance_invariant():
    near = feats(front(face_w=0.20, neck_h=0.30, shoulder_w=0.50), FRONT)
    far = feats(front(face_w=0.10, neck_h=0.15, shoulder_w=0.25), FRONT)
    assert near.ok and far.ok
    for k in ("face_ratio", "neck_ratio"):
        assert near.values[k] == pytest.approx(far.values[k], rel=1e-6)


def test_front_forward_head_scores_bad():
    base = feats(front(), FRONT).values
    upright = posture_score(feats(front(), FRONT).values, base, FRONT, S)
    forward = posture_score(feats(front(face_w=0.16 * 1.12, neck_h=0.25 * 0.9), FRONT).values, base, FRONT, S)
    assert upright.value == pytest.approx(0.0, abs=1e-9)
    assert forward.value >= 1.0


def test_front_neck_drop_alone_scores_bad():
    base = feats(front(), FRONT).values
    sc = posture_score(feats(front(neck_h=0.25 * 0.8), FRONT).values, base, FRONT, S)
    assert sc.value == pytest.approx(0.2 / 0.15 * S.sensitivity, rel=1e-6)  # 허용 폭 = 15% / 민감도


def test_sensitivity_scales_threshold():
    base = feats(front(), FRONT).values
    v = feats(front(face_w=0.16 * 1.06), FRONT).values
    assert posture_score(v, base, FRONT, Settings(sensitivity=1.0)).value < 1.0
    assert posture_score(v, base, FRONT, Settings(sensitivity=2.0)).value >= 1.0


def test_front_hidden_eyes_is_unknown():
    f = feats(front(eye_vis=0.1), FRONT)
    assert not f.ok and "눈" in f.reason


def test_front_turned_head_is_unknown():
    f = feats(front(nose_dx=0.06), FRONT)
    assert not f.ok and "돌리" in f.reason


def test_no_person_is_unknown():
    assert not feats(None, FRONT).ok



def test_side_mode_is_not_supported():
    with pytest.raises(ValueError):
        compute_features(front(), "side", W, H, S)
