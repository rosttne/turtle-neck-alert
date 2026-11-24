"""하루 리포트: 바른 자세 비율과 시간대별 기록."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .config import BAD, GOOD  # noqa: E402
from .storage import Storage  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GOOD_COLOR, BAD_COLOR = "#2a78d6", "#eb6834"
KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]


def _korean_font() -> str | None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((name for name in KOREAN_FONTS if name in installed), None)


@dataclass
class DailySummary:
    day: date
    good_sec: int = 0
    bad_sec: int = 0
    unknown_sec: int = 0
    alerts: int = 0
    naive_alerts: int = 0        # 나쁜 자세가 될 때마다 바로 울렸다면의 알림 수 (비교용)
    longest_bad_sec: float = 0.0
    hourly: dict[int, tuple[int, int]] = field(default_factory=dict)  # 시 -> (바른 초, 나쁜 초)

    @property
    def measured_sec(self) -> int:
        return self.good_sec + self.bad_sec

    @property
    def good_ratio(self) -> float | None:
        return self.good_sec / self.measured_sec if self.measured_sec else None


def daily_summary(storage: Storage, user: str, day: date) -> DailySummary | None:
    uid = storage.user_id(user)
    if uid is None:
        return None
    summary = DailySummary(day)
    prev = GOOD
    for ts, status, _ in storage.samples_on(uid, day):
        hour = datetime.fromtimestamp(ts).hour
        g, b = summary.hourly.get(hour, (0, 0))
        if status == GOOD:
            summary.good_sec += 1
            summary.hourly[hour] = (g + 1, b)
        elif status == BAD:
            summary.bad_sec += 1
            summary.hourly[hour] = (g, b + 1)
            if prev == GOOD:
                summary.naive_alerts += 1
        else:
            summary.unknown_sec += 1
        if status in (GOOD, BAD):
            prev = status
    alerts = storage.alerts_on(uid, day)
    summary.alerts = len(alerts)
    summary.longest_bad_sec = max((sec for _, sec in alerts), default=0.0)
    return summary


def _fmt(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}시간 {m}분"
    if m:
        return f"{m}분 {s}초"
    return f"{s}초"


def summary_markdown(user: str, summary: DailySummary | None) -> str:
    if summary is None or summary.measured_sec == 0:
        return f"**{user}** 님의 기록이 이 날짜에 없어요. 실시간 확인 탭에서 측정을 먼저 해 주세요."
    ratio = summary.good_ratio * 100
    lines = [
        f"### {summary.day:%Y-%m-%d} · {user}",
        f"# 바른 자세 {ratio:.0f}%",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| 측정 시간 | {_fmt(summary.measured_sec)} |",
        f"| 바른 자세 | {_fmt(summary.good_sec)} |",
        f"| 거북목 자세 | {_fmt(summary.bad_sec)} |",
        f"| 알림 횟수 | {summary.alerts}회 |",
    ]
    if summary.naive_alerts:
        cut = (1 - summary.alerts / summary.naive_alerts) * 100
        lines.append(f"| 즉시 알림이었다면 | {summary.naive_alerts}회 → 30초 규칙으로 {cut:.0f}% 감소 |")
    if summary.unknown_sec:
        lines.append(f"| 인식 안 됨(자리 비움 등) | {_fmt(summary.unknown_sec)} |")
    return "\n".join(lines)


def hourly_chart(summary: DailySummary | None):
    """시간대별 바른/거북목 자세 시간(분) 누적 막대 그래프."""
    font = _korean_font()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False
    labels = ("바른 자세", "거북목", "시", "분", "시간대별 자세 기록") if font else (
        "Good", "Forward head", "h", "min", "Posture by hour")

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    if not summary or not summary.hourly:
        ax.text(0.5, 0.5, "기록 없음" if font else "No data", ha="center", va="center", color=INK_2, fontsize=12)
        ax.set_axis_off()
        return fig

    hours = sorted(summary.hourly)
    good = [summary.hourly[h][0] / 60 for h in hours]
    bad = [summary.hourly[h][1] / 60 for h in hours]
    x = list(range(len(hours)))
    ax.bar(x, good, width=0.6, color=GOOD_COLOR, edgecolor=SURFACE, linewidth=2, label=labels[0])
    ax.bar(x, bad, width=0.6, bottom=good, color=BAD_COLOR, edgecolor=SURFACE, linewidth=2, label=labels[1])
    ax.set_xticks(x, [f"{h}{labels[2]}" for h in hours], color=INK_2)
    ax.set_xlim(-0.6, max(len(hours), 8) - 0.4)  # 기록이 몇 시간뿐이어도 막대가 지나치게 넓어지지 않게
    ax.set_ylabel(f"({labels[3]})", color=INK_2, rotation=0, ha="right", va="center")
    ax.set_title(labels[4], loc="left", color=INK, fontsize=12)
    ax.tick_params(colors=INK_2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, labelcolor=INK)
    fig.tight_layout()
    return fig
