from datetime import date, datetime

from posture.calibration import CalibrationCollector
from posture.config import BAD, FRONT, GOOD, SIDE, Settings
from posture.metrics import compute_features
from posture.report import daily_summary, hourly_chart, summary_markdown
from posture.storage import Storage
from tests.helpers import H, W, front, side

S = Settings()


def collect(mode, frames):
    c = CalibrationCollector(mode, 0.0, S)
    for lms in frames:
        c.add(compute_features(lms, mode, W, H, S))
    return c


def test_calibration_success_uses_median():
    frames = [front(face_w=0.16 + d) for d in (-0.002, 0, 0.002)] * 5
    res = collect(FRONT, frames).finalize()
    assert res.ok
    assert abs(res.baseline["face_ratio"] - 0.16 / 0.40) < 1e-6


def test_calibration_fails_with_too_few_frames():
    res = collect(FRONT, [front()] * 3 + [None] * 20).finalize()
    assert not res.ok and "인식" in res.message


def test_calibration_fails_when_moving():
    frames = [front(face_w=w) for w in (0.12, 0.20) * 8]
    res = collect(FRONT, frames).finalize()
    assert not res.ok and "움직임" in res.message


def test_side_calibration():
    res = collect(SIDE, [side(forward_px=20)] * 12).finalize()
    assert res.ok and 70 < res.baseline["angle"] < 90


def test_storage_and_report(tmp_path):
    db = Storage(tmp_path / "t.db")
    uid = db.get_or_create_user("민지")
    assert db.get_or_create_user("민지") == uid
    db.save_baseline(uid, FRONT, {"face_ratio": 0.4})
    db.save_baseline(uid, FRONT, {"face_ratio": 0.5})
    assert db.get_baseline(uid, FRONT) == {"face_ratio": 0.5}
    assert db.get_baseline(uid, SIDE) is None

    base = datetime(2026, 11, 12, 14, 0, 0).timestamp()
    for i in range(90):
        db.add_sample(uid, FRONT, base + i, GOOD if i < 60 else BAD, 0.1)
    db.add_alert(uid, FRONT, base + 89, 30.0)
    summary = daily_summary(db, "민지", date(2026, 11, 12))
    assert summary.good_sec == 60 and summary.bad_sec == 30 and summary.alerts == 1
    assert abs(summary.good_ratio - 2 / 3) < 1e-9
    md = summary_markdown("민지", summary)
    assert "67%" in md and "1회" in md
    assert hourly_chart(summary) is not None
    assert "기록이" in summary_markdown("민지", daily_summary(db, "민지", date(2026, 11, 13)))


def test_delete_user_removes_only_that_user(tmp_path):
    db = Storage(tmp_path / "d.db")
    a, b = db.get_or_create_user("민지"), db.get_or_create_user("준호")
    base = datetime(2026, 11, 24, 10, 0, 0).timestamp()
    for uid in (a, b):
        db.save_baseline(uid, FRONT, {"face_ratio": 0.4})
        for i in range(5):
            db.add_sample(uid, FRONT, base + i, GOOD, 0.1)
        db.add_alert(uid, FRONT, base + 4, 30.0)

    counts = db.delete_user("민지")
    assert counts == {"alerts": 1, "samples": 5, "baselines": 1}
    assert db.list_users() == ["준호"]
    assert db.user_id("민지") is None
    assert daily_summary(db, "민지", date(2026, 11, 24)) is None
    assert daily_summary(db, "준호", date(2026, 11, 24)).good_sec == 5   # 다른 사람 기록은 그대로
    assert db.delete_user("없는사람") is None
    # 같은 이름으로 다시 만들면 빈 상태로 시작한다
    new_id = db.get_or_create_user("민지")
    assert db.get_baseline(new_id, FRONT) is None


def test_naive_alert_count(tmp_path):
    """잠깐씩 숙였다 드는 패턴: 즉시 알림이면 3번, 30초 규칙이면 0번."""
    db = Storage(tmp_path / "n.db")
    uid = db.get_or_create_user("a")
    base = datetime(2026, 11, 12, 10, 0, 0).timestamp()
    pattern = [GOOD] * 5 + [BAD] * 3 + ["unknown"] * 2 + [BAD] * 2 + [GOOD] * 4 + [BAD] * 5 + [GOOD] * 3 + [BAD] * 2
    for i, st in enumerate(pattern):
        db.add_sample(uid, FRONT, base + i, st, None)
    summary = daily_summary(db, "a", date(2026, 11, 12))
    assert summary.naive_alerts == 3
    assert "3회 → 30초 규칙으로 100% 감소" in summary_markdown("a", summary)
