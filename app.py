"""거북목 알리미 웹 화면 (Gradio).

실행: python app.py  →  브라우저에서 http://127.0.0.1:7860
"""

from __future__ import annotations

import base64
import html
import io
import os
import threading
import time
import wave
from datetime import date, datetime
from pathlib import Path

import gradio as gr
import numpy as np

from posture.config import FRONT, SIDE, Settings
from posture.pose import PoseEstimator
from posture.report import daily_summary, hourly_chart, summary_markdown
from posture.session import Session, View
from posture.storage import Storage

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("POSTURE_DB", ROOT / "data" / "posture.db"))
MODEL_VARIANT = os.environ.get("POSE_MODEL_VARIANT", "full")
STREAM_EVERY = float(os.environ.get("STREAM_EVERY", "0.2"))  # 초당 5장 처리

MODE_CHOICES = [("정면 (노트북 웹캠)", FRONT), ("측면 (옆에 둔 카메라)", SIDE)]
STATE_COLORS = {
    "check": ("#2a78d6", "#eaf2fc"),
    "calibrating": ("#2a78d6", "#eaf2fc"),
    "good": ("#1f7a4d", "#e8f5ee"),
    "warning": ("#a66a00", "#fff4dc"),
    "alert": ("#c62f2f", "#fdeaea"),
    "unknown": ("#5f5e5a", "#f1f0ed"),
}


def _beep_wav() -> str:
    rate = 22050
    t = np.linspace(0, 0.25, int(rate * 0.25), endpoint=False)
    tone = lambda f: (0.4 * np.sin(2 * np.pi * f * t) * np.hanning(t.size))  # noqa: E731
    pcm = (np.concatenate([tone(880), np.zeros(rate // 20), tone(660)]) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode()


BEEP_HTML = f'<audio autoplay src="data:audio/wav;base64,{_beep_wav()}"></audio>'

estimator: PoseEstimator | None = None
storage = Storage(DB_PATH)
sessions: dict[str, Session] = {}


def get_estimator() -> PoseEstimator:
    global estimator
    if estimator is None:
        estimator = PoseEstimator(MODEL_VARIANT)
    return estimator


def get_session(request: gr.Request) -> Session:
    key = request.session_hash or "local"
    if key not in sessions:
        sess = Session(get_estimator(), storage, Settings())
        sess.sound_until = 0.0
        sess.busy = threading.Lock()
        sessions[key] = sess
    return sessions[key]


def render_status(view: View, sound: bool = False) -> str:
    fg, bg = STATE_COLORS.get(view.state, STATE_COLORS["unknown"])
    parts = [
        f'<div class="status-card" style="border-color:{fg};background:{bg}">',
        f'<div class="status-title" style="color:{fg}">{html.escape(view.title)}</div>',
    ]
    if view.detail:
        parts.append(f'<div class="status-detail">{html.escape(view.detail)}</div>')
    if view.state in ("warning", "alert") and view.hold_sec:
        pct = min(view.bad_elapsed / view.hold_sec, 1.0) * 100
        parts.append(f'<div class="status-bar"><div style="width:{pct:.0f}%;background:{fg}"></div></div>')
    for tip in view.tips:
        if tip:
            parts.append(f'<div class="status-tip">• {html.escape(tip)}</div>')
    parts.append("</div>")
    if sound:
        parts.append(BEEP_HTML)
    return "".join(parts)


INITIAL_STATUS = render_status(View("check", "check", "카메라를 켜 주세요",
                                    "왼쪽 화면의 카메라 버튼을 눌러 웹캠을 켜면 분석이 시작됩니다."))


def on_frame(frame, request: gr.Request):
    if frame is None:
        return gr.skip(), gr.skip()
    sess = get_session(request)
    if not sess.busy.acquire(blocking=False):  # 앞 프레임을 처리 중이면 이번 프레임은 건너뛴다
        return gr.skip(), gr.skip()
    now = time.time()
    try:
        image, view = sess.process(frame, now)
    except Exception as exc:  # 한 프레임 오류로 스트리밍이 멈추지 않게
        return gr.skip(), render_status(View("check", "unknown", "분석 중 오류가 났어요", str(exc)))
    finally:
        sess.busy.release()
    if view.alert:
        sess.sound_until = now + 1.5
    return image, render_status(view, sound=now < sess.sound_until)


def on_select(user, mode, request: gr.Request):
    sess = get_session(request)
    msg = sess.select(user, mode)
    return msg, gr.update(choices=storage.list_users())


def on_calibrate(request: gr.Request):
    return get_session(request).start_calibration(time.time())


def on_settings(sensitivity, hold_sec, request: gr.Request):
    get_session(request).apply_settings(sensitivity, hold_sec)


def on_delete_user(name, confirmed, current_user):
    """사용자 관리 탭: 선택한 사용자와 그 기록을 모두 지운다."""
    keep = gr.skip()
    if not name:
        return "지울 사용자를 선택해 주세요.", keep, keep, keep, keep
    if not confirmed:
        return "삭제하려면 확인란에 체크해 주세요.", keep, keep, keep, keep
    counts = storage.delete_user(name)
    if counts is None:
        return f"'{name}' 사용자를 찾을 수 없어요.", keep, keep, keep, keep
    for sess in list(sessions.values()):  # 지금 그 사용자로 측정 중인 화면은 처음 상태로 되돌린다
        if sess.user == name:
            with sess.busy:
                sess.select(None, sess.mode)
    users = storage.list_users()
    live_user = gr.update(choices=users, value=None) if current_user == name else gr.update(choices=users)
    msg = (f"'{name}' 사용자를 삭제했어요. (측정 기록 {counts['samples']}개, 알림 기록 {counts['alerts']}개, "
           f"기준 자세 {counts['baselines']}개)")
    return msg, gr.update(choices=users, value=None), gr.update(value=False), live_user, gr.update(choices=users, value=None)


def on_report(user, day_text):
    try:
        day = datetime.strptime((day_text or "").strip(), "%Y-%m-%d").date()
    except ValueError:
        return "날짜는 2026-11-12 형식으로 입력해 주세요.", hourly_chart(None)
    if not user:
        return "사용자를 선택해 주세요.", hourly_chart(None)
    summary = daily_summary(storage, user, day)
    return summary_markdown(user, summary), hourly_chart(summary)


CSS = """
.status-card {border:2px solid; border-radius:12px; padding:14px 16px;}
.status-title {font-size:1.35rem; font-weight:700; margin-bottom:4px;}
.status-detail {font-size:0.95rem; margin-bottom:6px;}
.status-tip {font-size:0.9rem; color:#52514e;}
.status-bar {height:8px; background:#e4e3df; border-radius:4px; overflow:hidden; margin:8px 0;}
.status-bar > div {height:100%;}
"""

GUIDE = """
### 사용 순서
1. **사용자 이름**을 입력하거나 고르고, **카메라 방향**을 선택합니다.
2. 왼쪽 웹캠을 켜고 머리부터 양쪽 어깨까지 보이게 앉습니다.
3. 등을 펴고 바르게 앉은 상태에서 **기준 자세 등록**을 누르고 5초간 가만히 있습니다.
4. 이후 기준보다 고개가 앞으로 나온 자세가 **30초 이상** 이어지면 소리와 함께 알려 줍니다.

### 알아 두세요
- 영상은 저장하지 않고, 1초마다 '바른 자세/거북목' 판정 결과만 기록합니다.
- 앉는 위치나 노트북 화면 각도를 크게 바꾸면 기준 자세를 다시 등록하세요.
- 정면 카메라는 '내 기준 자세보다 얼마나 달라졌는지'로 판단합니다. 더 정확한 목 각도가 필요하면 휴대폰 등을 옆에 두고 **측면 모드**를 쓰세요.
- 의학적 진단 도구가 아니라 자세 습관을 돕는 알림 도구입니다.
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="거북목 알리미") as demo:
        gr.Markdown("# 거북목 알리미\n웹캠으로 자세를 확인하고, 거북목 자세가 30초 이상 이어지면 알려 드려요.")
        with gr.Tab("실시간 자세 확인"):
            with gr.Row():
                with gr.Column(scale=3):
                    with gr.Row():
                        cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="웹캠",
                                       webcam_options=gr.WebcamOptions(mirror=True))
                        out = gr.Image(label="분석 화면", interactive=False, buttons=["fullscreen"])
                with gr.Column(scale=2):
                    status = gr.HTML(INITIAL_STATUS)
                    user = gr.Dropdown(choices=storage.list_users(), value=None, allow_custom_value=True,
                                       label="사용자 이름", info="처음이면 이름을 입력한 뒤 Enter")
                    mode = gr.Radio(MODE_CHOICES, value=FRONT, label="카메라 방향")
                    calib = gr.Button("기준 자세 등록 (5초)", variant="primary")
                    message = gr.Markdown()
                    with gr.Accordion("설정", open=False):
                        sens = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="민감도",
                                         info="높을수록 작은 변화에도 거북목으로 판정")
                        hold = gr.Slider(10, 120, value=30, step=5, label="알림까지 기다릴 시간(초)")
            gr.Markdown(GUIDE)

            cam.stream(on_frame, inputs=[cam], outputs=[out, status], stream_every=STREAM_EVERY,
                       time_limit=None, concurrency_limit=None, show_progress="hidden")
            user.change(on_select, [user, mode], [message, user])
            mode.change(on_select, [user, mode], [message, user])
            calib.click(on_calibrate, None, message)
            sens.change(on_settings, [sens, hold], None)
            hold.change(on_settings, [sens, hold], None)

        with gr.Tab("오늘의 리포트") as report_tab:
            with gr.Row():
                r_user = gr.Dropdown(choices=storage.list_users(), label="사용자")
                r_day = gr.Textbox(value=date.today().isoformat(), label="날짜 (YYYY-MM-DD)")
                r_btn = gr.Button("리포트 보기", variant="primary")
            r_md = gr.Markdown()
            r_plot = gr.Plot(label="시간대별 기록")
            r_btn.click(on_report, [r_user, r_day], [r_md, r_plot])
            report_tab.select(lambda: gr.update(choices=storage.list_users()), None, r_user)

        with gr.Tab("사용자 관리") as manage_tab:
            gr.Markdown("사용자를 삭제하면 그 사용자의 **기준 자세, 측정 기록, 알림 기록이 모두 지워지고 되돌릴 수 없어요.**")
            with gr.Row():
                m_user = gr.Dropdown(choices=storage.list_users(), label="삭제할 사용자")
                m_confirm = gr.Checkbox(label="기록이 모두 지워지는 것을 확인했어요")
            m_btn = gr.Button("선택한 사용자 삭제", variant="stop")
            m_msg = gr.Markdown()
            m_btn.click(on_delete_user, [m_user, m_confirm, user], [m_msg, m_user, m_confirm, user, r_user])
            manage_tab.select(lambda: gr.update(choices=storage.list_users()), None, m_user)
    return demo


if __name__ == "__main__":
    get_estimator()  # 시작할 때 모델을 준비해 첫 화면 지연을 줄인다
    build_ui().queue().launch(
        server_name=os.environ.get("HOST", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", "7860")),
        css=CSS,
        theme=gr.themes.Soft(),
    )
