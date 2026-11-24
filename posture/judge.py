"""프레임 판정과 '30초 지속' 규칙 (팀이 직접 만든 핵심 로직 2).

- Smoother: 지표가 프레임마다 흔들리는 것을 평균 필터로 줄인다.
- FrameClassifier: 점수 → 바른/나쁜 자세. 두 개의 문턱값(히스테리시스)으로 깜빡임을 막는다.
- SustainJudge: 나쁜 자세가 hold_sec 이상 이어질 때만 알림을 낸다.
  잠깐 숙였다 드는 동작, 잠깐 자리를 비우는 경우는 세지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import BAD, GOOD, UNKNOWN, Settings


class Smoother:
    """지수 이동 평균. 사람이 잠깐(gap_sec 이상) 안 보이면 새로 시작한다."""

    def __init__(self, alpha: float, gap_sec: float = 2.0):
        self.alpha = alpha
        self.gap_sec = gap_sec
        self._values: dict[str, float] | None = None
        self._last_ts: float | None = None

    def update(self, values: dict[str, float], ts: float) -> dict[str, float]:
        if self._values is None or self._last_ts is None or ts - self._last_ts > self.gap_sec:
            self._values = dict(values)
        else:
            a = self.alpha
            self._values = {k: a * v + (1 - a) * self._values.get(k, v) for k, v in values.items()}
        self._last_ts = ts
        return dict(self._values)

    def reset(self) -> None:
        self._values = None
        self._last_ts = None


class FrameClassifier:
    def __init__(self, settings: Settings):
        self.s = settings
        self.state = GOOD

    def update(self, score: float | None) -> str:
        if score is None:
            return UNKNOWN
        if score >= self.s.bad_on:
            self.state = BAD
        elif score <= self.s.good_off:
            self.state = GOOD
        return self.state  # 두 문턱값 사이에서는 직전 상태 유지


@dataclass
class Verdict:
    state: str             # good / warning / alert / unknown
    bad_elapsed: float     # 나쁜 자세가 이어진 시간(초)
    alert: bool            # 이번 프레임에 알림을 새로 울려야 하는지


class SustainJudge:
    def __init__(self, settings: Settings):
        self.s = settings
        self.bad_start: float | None = None
        self.good_since: float | None = None
        self.unknown_since: float | None = None
        self.last_alert: float | None = None

    def reset(self) -> None:
        self.bad_start = self.good_since = self.unknown_since = self.last_alert = None

    def update(self, status: str, ts: float) -> Verdict:
        s = self.s
        if status == UNKNOWN:
            if self.unknown_since is None:
                self.unknown_since = ts
            if ts - self.unknown_since >= s.lost_reset_sec:
                self.bad_start = None
                self.last_alert = None
            elapsed = ts - self.bad_start if self.bad_start is not None else 0.0
            return Verdict(UNKNOWN, elapsed, False)
        self.unknown_since = None

        if status == BAD:
            self.good_since = None
            if self.bad_start is None:
                self.bad_start = ts
        else:  # GOOD
            if self.good_since is None:
                self.good_since = ts
            if self.bad_start is not None and ts - self.good_since >= s.recover_sec:
                self.bad_start = None
                self.last_alert = None

        if self.bad_start is None:
            return Verdict(GOOD, 0.0, False)

        elapsed = ts - self.bad_start
        if elapsed < s.hold_sec:
            return Verdict("warning" if status == BAD else GOOD, elapsed, False)

        fire = self.last_alert is None or ts - self.last_alert >= s.repeat_sec
        if fire:
            self.last_alert = ts
        return Verdict("alert" if status == BAD else GOOD, elapsed, fire)
