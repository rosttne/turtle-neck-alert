from posture.config import BAD, GOOD, UNKNOWN, Settings
from posture.judge import FrameClassifier, Smoother, SustainJudge


def run(judge, status, start, seconds, step=0.2):
    t, out = start, None
    fired = 0
    while t < start + seconds - 1e-9:
        out = judge.update(status, t)
        fired += out.alert
        t = round(t + step, 6)
    return t, out, fired


def test_alert_only_after_hold_seconds():
    j = SustainJudge(Settings(hold_sec=30))
    t, v, fired = run(j, BAD, 0, 29.8)
    assert v.state == "warning" and fired == 0
    t, v, fired = run(j, BAD, t, 0.4)
    assert v.state == "alert" and fired == 1


def test_short_good_flicker_does_not_reset():
    j = SustainJudge(Settings(hold_sec=30, recover_sec=3))
    t, _, _ = run(j, BAD, 0, 20)
    t, _, _ = run(j, GOOD, t, 1.0)        # 잠깐 바른 자세
    t, v, fired = run(j, BAD, t, 10)
    assert fired == 1 and v.state == "alert"


def test_recovering_for_3_seconds_resets():
    j = SustainJudge(Settings(hold_sec=30, recover_sec=3))
    t, _, _ = run(j, BAD, 0, 20)
    t, v, _ = run(j, GOOD, t, 3.2)
    assert v.bad_elapsed == 0
    t, v, fired = run(j, BAD, t, 20)
    assert fired == 0 and v.state == "warning"


def test_leaving_seat_resets_timer():
    j = SustainJudge(Settings(hold_sec=30, lost_reset_sec=5))
    t, _, _ = run(j, BAD, 0, 25)
    t, _, _ = run(j, UNKNOWN, t, 5.2)
    t, v, fired = run(j, BAD, t, 10)
    assert fired == 0


def test_repeat_alert_interval():
    j = SustainJudge(Settings(hold_sec=30, repeat_sec=60))
    _, _, fired = run(j, BAD, 0, 30 + 60 + 1)
    assert fired == 2


def test_classifier_hysteresis():
    c = FrameClassifier(Settings(bad_on=1.0, good_off=0.7))
    assert c.update(0.5) == GOOD
    assert c.update(1.1) == BAD
    assert c.update(0.8) == BAD      # 문턱값 사이: 유지
    assert c.update(0.6) == GOOD
    assert c.update(None) == UNKNOWN


def test_smoother_resets_after_gap():
    s = Smoother(alpha=0.5, gap_sec=2)
    assert s.update({"a": 0.0}, 0)["a"] == 0.0
    assert s.update({"a": 1.0}, 0.2)["a"] == 0.5
    assert s.update({"a": 1.0}, 5.0)["a"] == 1.0
