"""사용자 한 명의 측정 흐름: 카메라 점검 → 기준 자세 등록 → 실시간 판정.

화면(Gradio)과 분리해 두어서 웹캠 없이도 사진/영상으로 테스트할 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import CalibrationCollector
from .config import BAD, FRONT, GOOD, MODES, UNKNOWN, Settings
from .judge import FrameClassifier, Smoother, SustainJudge
from .metrics import Features, compute_features, posture_score
from .overlay import draw
from .pose import PoseEstimator
from .storage import Storage

CHECK, CALIBRATING, MONITORING = "check", "calibrating", "monitoring"


@dataclass
class View:
    """상태 패널에 보여줄 내용."""

    phase: str
    state: str                     # check / calibrating / good / warning / alert / unknown
    title: str
    detail: str = ""
    tips: list[str] = field(default_factory=list)
    bad_elapsed: float = 0.0
    hold_sec: float = 30.0
    alert: bool = False
    score: float | None = None


def resize_to(rgb: np.ndarray, max_width: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= max_width:
        return rgb
    return cv2.resize(rgb, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)


class Session:
    def __init__(self, estimator: PoseEstimator, storage: Storage, settings: Settings | None = None,
                 mirror: bool = True):
        self.est = estimator
        self.db = storage
        self.s = settings or Settings()
        self.mirror = mirror
        self.user: str | None = None
        self.user_id: int | None = None
        self.mode = FRONT
        self.baseline: dict[str, float] | None = None
        self.phase = CHECK
        self.calib: CalibrationCollector | None = None
        self.message = ""
        self.last_sample_ts = 0.0
        self.shift_since: float | None = None
        self._reset_judging()

    # ---------- 사용자 조작 ----------
    def _reset_judging(self) -> None:
        self.smoother = Smoother(self.s.ema_alpha)
        self.classifier = FrameClassifier(self.s)
        self.judge = SustainJudge(self.s)
        self.shift_since = None

    def select(self, user: str | None, mode: str) -> str:
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.calib = None
        self._reset_judging()
        name = (user or "").strip()
        if not name:
            self.user = self.user_id = self.baseline = None
            self.phase = CHECK
            self.message = "사용자 이름을 입력해 주세요."
            return self.message
        self.user = name
        self.user_id = self.db.get_or_create_user(name)
        self.baseline = self.db.get_baseline(self.user_id, mode)
        if self.baseline:
            self.phase = MONITORING
            self.message = f"{name} 님의 기준 자세를 불러왔어요. 측정을 시작합니다."
        else:
            self.phase = CHECK
            self.message = f"{name} 님은 이 카메라 방향의 기준 자세가 아직 없어요. 바르게 앉은 뒤 '기준 자세 등록'을 눌러 주세요."
        return self.message

    def start_calibration(self, ts: float) -> str:
        if not self.user:
            self.message = "먼저 사용자 이름을 입력해 주세요."
            return self.message
        self.calib = CalibrationCollector(self.mode, ts, self.s)
        self.phase = CALIBRATING
        self.message = "바른 자세를 5초 동안 유지해 주세요."
        return self.message

    def apply_settings(self, sensitivity: float | None = None, hold_sec: float | None = None) -> None:
        if sensitivity is not None:
            self.s.sensitivity = float(sensitivity)
        if hold_sec is not None:
            self.s.hold_sec = float(hold_sec)

    # ---------- 프레임 처리 ----------
    def process(self, rgb: np.ndarray, ts: float) -> tuple[np.ndarray, View]:
        if self.mirror:
            rgb = rgb[:, ::-1]
        rgb = resize_to(np.ascontiguousarray(rgb), self.s.max_width)
        h, w = rgb.shape[:2]
        feats = compute_features(self.est.detect(rgb), self.mode, w, h, self.s)

        if self.phase == CALIBRATING:
            return self._calibrating(rgb, feats, ts)
        if self.phase == MONITORING and self.baseline:
            return self._monitoring(rgb, feats, ts)
        return self._checking(rgb, feats)

    def _checking(self, rgb: np.ndarray, f: Features) -> tuple[np.ndarray, View]:
        tips = []
        if not self.user:
            tips.append("오른쪽에 사용자 이름을 입력하세요.")
        if f.ok:
            title = "카메라 준비 완료"
            tips.append("바르게 앉은 뒤 '기준 자세 등록'을 누르세요.")
        else:
            title = "카메라 위치를 확인해 주세요"
            tips.append(f.reason)
            tips.append(self._placement_tip())
        return draw(rgb, f, "check", "ready" if f.ok else ""), View(CHECK, "check", title, self.message, tips)

    def _placement_tip(self) -> str:
        if self.mode == FRONT:
            return "정면 모드: 머리부터 양쪽 어깨까지 화면에 들어오게 앉아 주세요."
        return "측면 모드: 카메라를 몸 옆 1m 정도에 어깨 높이로 두고 귀와 어깨가 보이게 해 주세요."

    def _calibrating(self, rgb: np.ndarray, f: Features, ts: float) -> tuple[np.ndarray, View]:
        assert self.calib is not None
        self.calib.add(f)
        if not self.calib.done(ts):
            left = self.calib.remaining(ts)
            progress = 1 - left / self.s.calib_sec
            tips = [] if f.ok else [f.reason]
            view = View(CALIBRATING, "calibrating", f"기준 자세 등록 중… {left:.0f}초",
                        "등을 펴고 화면을 바라본 채 가만히 있어 주세요.", tips)
            return draw(rgb, f, "calibrating", f"{left:.0f}s", progress), view

        result = self.calib.finalize()
        self.calib = None
        self.message = result.message
        if result.ok and self.user_id is not None:
            self.db.save_baseline(self.user_id, self.mode, result.baseline)
            self.baseline = result.baseline
            self.phase = MONITORING
            self._reset_judging()
            return draw(rgb, f, "good", "saved"), View(MONITORING, GOOD, "등록 완료! 측정을 시작합니다", result.message)
        self.phase = CHECK
        return draw(rgb, f, "check"), View(CHECK, "check", "등록 실패", result.message, [self._placement_tip()])

    def _monitoring(self, rgb: np.ndarray, f: Features, ts: float) -> tuple[np.ndarray, View]:
        assert self.baseline is not None
        tips: list[str] = []
        score = None
        line = ""
        if f.ok:
            smoothed = self.smoother.update(f.values, ts)
            sc = posture_score(smoothed, self.baseline, self.mode, self.s)
            score = sc.value
            line = sc.text
            status = self.classifier.update(score)
            tips.extend(self._camera_shift_tip(smoothed, ts))
        else:
            status = UNKNOWN
        verdict = self.judge.update(status, ts)

        if ts - self.last_sample_ts >= self.s.sample_interval_sec and self.user_id is not None:
            self.db.add_sample(self.user_id, self.mode, ts, status, score)
            self.last_sample_ts = ts
        if verdict.alert and self.user_id is not None:
            self.db.add_alert(self.user_id, self.mode, ts, verdict.bad_elapsed)

        hold = self.s.hold_sec
        if verdict.state == "unknown":
            view = View(MONITORING, "unknown", "자세를 확인할 수 없어요", f.reason, tips)
        elif verdict.state == "alert":
            view = View(MONITORING, "alert", "자세를 바로 해 주세요!",
                        f"거북목 자세가 {verdict.bad_elapsed:.0f}초째 이어지고 있어요. 턱을 당기고 등을 펴 주세요.",
                        tips, verdict.bad_elapsed, hold, verdict.alert, score)
        elif verdict.state == "warning":
            view = View(MONITORING, "warning", f"거북목 감지 · {verdict.bad_elapsed:.0f}초째",
                        f"{hold:.0f}초 동안 이어지면 알려 드릴게요.", tips, verdict.bad_elapsed, hold, False, score)
        else:
            view = View(MONITORING, GOOD, "바른 자세예요", "", tips, verdict.bad_elapsed, hold, False, score)
        progress = min(verdict.bad_elapsed / hold, 1.0) if verdict.bad_elapsed else None
        return draw(rgb, f, view.state, line, progress), view

    def _camera_shift_tip(self, values: dict[str, float], ts: float) -> list[str]:
        """앉은 거리나 카메라 위치가 크게 바뀌면 기준 자세 재등록을 권한다(정면 모드)."""
        if self.mode != FRONT or not self.baseline or not self.baseline.get("shoulder_w_rel"):
            return []
        change = abs(values["shoulder_w_rel"] / self.baseline["shoulder_w_rel"] - 1)
        if change < self.s.camera_shift_ratio:
            self.shift_since = None
            return []
        if self.shift_since is None:
            self.shift_since = ts
        if ts - self.shift_since >= self.s.camera_shift_sec:
            return ["앉은 거리나 카메라 위치가 등록할 때와 많이 달라요. 정확도를 위해 기준 자세를 다시 등록해 주세요."]
        return []


__all__ = ["Session", "View", "CHECK", "CALIBRATING", "MONITORING", "BAD", "GOOD"]
