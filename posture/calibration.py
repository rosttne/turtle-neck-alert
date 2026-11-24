"""개인 기준 자세 등록 (교수님 피드백: 사용자가 각자 정상 자세를 등록).

바른 자세로 calib_sec(기본 5초) 동안 앉아 있으면 그동안의 지표 중앙값을
그 사람의 기준으로 저장한다. 움직임이 많거나 사람이 잘 안 보이면 실패시키고
다시 등록하도록 안내한다.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .config import FRONT, SIDE, Settings
from .metrics import Features

KEYS = {FRONT: ("face_ratio", "neck_ratio", "shoulder_w_rel"), SIDE: ("angle", "neck_len")}


@dataclass
class CalibrationResult:
    ok: bool
    message: str
    baseline: dict[str, float] = field(default_factory=dict)


class CalibrationCollector:
    def __init__(self, mode: str, started_at: float, settings: Settings):
        self.mode = mode
        self.started_at = started_at
        self.s = settings
        self.samples: list[dict[str, float]] = []
        self.rejected = 0
        self.last_reason = ""

    def add(self, features: Features) -> None:
        if features.mode != self.mode:
            return
        if features.ok:
            self.samples.append({k: features.values[k] for k in KEYS[self.mode]})
        else:
            self.rejected += 1
            self.last_reason = features.reason

    def remaining(self, ts: float) -> float:
        return max(0.0, self.s.calib_sec - (ts - self.started_at))

    def done(self, ts: float) -> bool:
        return self.remaining(ts) <= 0

    def finalize(self) -> CalibrationResult:
        s = self.s
        if len(self.samples) < s.calib_min_frames:
            why = f" ({self.last_reason})" if self.last_reason else ""
            return CalibrationResult(
                False,
                f"자세가 충분히 인식되지 않았어요{why}. 카메라에 귀와 어깨가 모두 보이게 앉은 뒤 다시 등록해 주세요.",
            )
        cols = {k: [x[k] for x in self.samples] for k in KEYS[self.mode]}
        baseline = {k: statistics.median(v) for k, v in cols.items()}

        if self.mode == FRONT:
            for k in ("face_ratio", "neck_ratio"):
                mean = statistics.fmean(cols[k])
                cv = statistics.pstdev(cols[k]) / abs(mean) if mean else 1.0
                if cv > s.calib_max_cv:
                    return CalibrationResult(False, "등록하는 동안 움직임이 컸어요. 5초 동안 가만히 바른 자세를 유지해 주세요.")
            if baseline["neck_ratio"] <= 0:
                return CalibrationResult(False, "귀가 어깨보다 아래에 있어요. 카메라 높이를 확인해 주세요.")
        else:
            if statistics.pstdev(cols["angle"]) > s.calib_max_angle_std:
                return CalibrationResult(False, "등록하는 동안 움직임이 컸어요. 5초 동안 가만히 바른 자세를 유지해 주세요.")

        baseline["frames"] = float(len(self.samples))
        return CalibrationResult(True, f"기준 자세를 등록했어요 (사용한 프레임 {len(self.samples)}개).", baseline)
