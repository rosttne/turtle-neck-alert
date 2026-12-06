# Linux 설치·실행 로그

> 최소 요구사항 "Linux 환경에서 설치 또는 실행"의 근거.
> 1장은 초기 개발 환경(클라우드 Ubuntu 서버)의 실제 출력이다. **2장에 팀원 맥북에서 실행한 결과를 추가해야 한다.**
> 맥(macOS)은 Linux가 아니므로 ① 맥에서 직접 실행 ② Docker 리눅스 컨테이너 안에서 실행, 두 가지를 모두 기록한다.

## 1. 개발 환경 실행 기록 (2026-11-13)

### 환경
```
$ cat /etc/os-release | head -1
PRETTY_NAME="Ubuntu 24.04.5 LTS"
$ uname -srm
Linux 6.18.44-fc-v378 x86_64
$ python3 --version
Python 3.12.3
```

### 설치
```
$ python3 -m venv .venv && source .venv/bin/activate
$ pip install -r requirements-dev.txt
(설치된 주요 버전)
gradio                6.31.0
matplotlib            3.11.2
mediapipe             1.2.2
numpy                 2.5.4
pytest                9.2.0
```

### 테스트
```
$ pytest -v
test_calibration_storage.py::test_calibration_success_uses_median PASSED
test_calibration_storage.py::test_calibration_fails_with_too_few_frames PASSED
test_calibration_storage.py::test_calibration_fails_when_moving PASSED
test_calibration_storage.py::test_side_calibration PASSED
test_calibration_storage.py::test_storage_and_report PASSED
test_calibration_storage.py::test_naive_alert_count PASSED
test_judge.py::test_alert_only_after_hold_seconds PASSED
test_judge.py::test_short_good_flicker_does_not_reset PASSED
test_judge.py::test_recovering_for_3_seconds_resets PASSED
test_judge.py::test_leaving_seat_resets_timer PASSED
test_judge.py::test_repeat_alert_interval PASSED
test_judge.py::test_classifier_hysteresis PASSED
test_judge.py::test_smoother_resets_after_gap PASSED
test_metrics.py::test_front_ratios_are_distance_invariant PASSED
test_metrics.py::test_front_forward_head_scores_bad PASSED
test_metrics.py::test_front_neck_drop_alone_scores_bad PASSED
test_metrics.py::test_sensitivity_scales_threshold PASSED
test_metrics.py::test_front_hidden_eyes_is_unknown PASSED
test_metrics.py::test_front_turned_head_is_unknown PASSED
test_metrics.py::test_no_person_is_unknown PASSED
test_metrics.py::test_side_angle[1] PASSED
test_metrics.py::test_side_angle[-1] PASSED
test_metrics.py::test_side_leaning_back_is_not_bad PASSED
test_metrics.py::test_side_drop_of_8_degrees_is_threshold PASSED
test_session_integration.py::test_full_flow_on_photo PASSED
============================== 25 passed in 2.48s ==============================
```
(통합 테스트는 정면 상반신 사진을 `tests/assets/person.jpg`에 넣었을 때 실행된다.)

### 원본 MediaPipe 재현
```
$ python tools/reproduce_mediapipe.py front_photo.png
front_photo.png: 관절 33개 검출, 34 ms
   0 nose             x=0.435 y=0.250 z=-0.830 vis=1.00
   3 left_eye_outer   x=0.501 y=0.222 z=-0.779 vis=1.00
   6 right_eye_outer  x=0.384 y=0.198 z=-0.795 vis=1.00
   7 left_ear         x=0.523 y=0.240 z=-0.436 vis=1.00
   8 right_ear        x=0.371 y=0.210 z=-0.493 vis=1.00
  11 left_shoulder    x=0.598 y=0.501 z=-0.166 vis=1.00
  12 right_shoulder   x=0.219 y=0.469 z=-0.354 vis=1.00
```

### 속도 측정
```
$ python tools/benchmark.py front_photo.png
| full (Tasks API) | 38 ms | 39 ms | 약 19% | 초당 26장 |
```

### 앱 실행
```
$ python app.py
* Running on local URL:  http://127.0.0.1:7860
```
브라우저 자동 시험(가짜 웹캠 영상, 알림 대기 10초 설정) 결과:
```
  8.3s 등록 완료! 측정을 시작합니다 | 기준 자세를 등록했어요 (사용한 프레임 26개).
 12.5s 거북목 감지 · 0초째 | 10초 동안 이어지면 알려 드릴게요.
 22.8s 자세를 바로 해 주세요! | 거북목 자세가 10초째 이어지고 있어요.
 32.0s 자세를 바로 해 주세요! | 거북목 자세가 20초째 이어지고 있어요.
audio element seen: True
```

## 2. 팀원 맥북 실행 기록 (11주차에 작성)

준비: 정면 상반신이 나온 본인 사진을 `tests/assets/person.jpg`로 저장한다. 이 폴더는 GitHub에 올라가지 않는다. 아래 명령을 맥 터미널(zsh)에 한 줄씩 붙여 넣고 출력을 그대로 복사해 둔다. `YOUR_ID`는 저장소를 만든 팀원의 GitHub 아이디로 바꾼다.

### ① 맥에서 직접 실행

```zsh
sw_vers
uname -srm
python3.12 --version
git clone https://github.com/YOUR_ID/turtle-neck-alert.git
cd turtle-neck-alert
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -v
python tools/reproduce_mediapipe.py tests/assets/person.jpg
python tools/benchmark.py tests/assets/person.jpg --variants lite full
```

### ② Docker 리눅스 컨테이너에서 실행 (Linux 요구사항)

Docker Desktop을 켠 상태에서:

```zsh
docker compose build
docker compose --profile check run --rm linux-check
docker compose --profile check run --rm linux-check python tools/reproduce_mediapipe.py tests/assets/person.jpg
docker compose up
```

첫 번째 `linux-check` 출력의 첫 줄이 `PRETTY_NAME="Debian GNU/Linux ..."`이면 리눅스에서 실행된 것이다. 마지막 명령으로 앱을 띄운 뒤 `http://localhost:7860` 화면을 캡처한다.

### 팀원 A
```
 Container turtle-neck-alert-linux-check-run-6aeb0428b78f Creating 
 Container turtle-neck-alert-linux-check-run-6aeb0428b78f Created 
PRETTY_NAME="Debian GNU/Linux 13 (trixie)"
Linux 7.0.12-linuxkit aarch64
Python 3.12.16
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.

[notice] A new release of pip is available: 25.0.1 -> 26.3
[notice] To update, run: pip install --upgrade pip
============================= test session starts ==============================
platform linux -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0 -- /usr/local/bin/python
cachedir: .pytest_cache
rootdir: /work
plugins: anyio-4.16.0
collecting ... collected 21 items

tests/test_calibration_storage.py::test_calibration_success_uses_median PASSED [  4%]
tests/test_calibration_storage.py::test_calibration_fails_with_too_few_frames PASSED [  9%]
tests/test_calibration_storage.py::test_calibration_fails_when_moving PASSED [ 14%]
tests/test_calibration_storage.py::test_storage_and_report PASSED        [ 19%]
tests/test_calibration_storage.py::test_naive_alert_count PASSED         [ 23%]
tests/test_judge.py::test_alert_only_after_hold_seconds PASSED           [ 28%]
tests/test_judge.py::test_short_good_flicker_does_not_reset PASSED       [ 33%]
tests/test_judge.py::test_recovering_for_3_seconds_resets PASSED         [ 38%]
tests/test_judge.py::test_leaving_seat_resets_timer PASSED               [ 42%]
tests/test_judge.py::test_repeat_alert_interval PASSED                   [ 47%]
tests/test_judge.py::test_classifier_hysteresis PASSED                   [ 52%]
tests/test_judge.py::test_smoother_resets_after_gap PASSED               [ 57%]
tests/test_metrics.py::test_front_ratios_are_distance_invariant PASSED   [ 61%]
tests/test_metrics.py::test_front_forward_head_scores_bad PASSED         [ 66%]
tests/test_metrics.py::test_front_neck_drop_alone_scores_bad PASSED      [ 71%]
tests/test_metrics.py::test_sensitivity_scales_threshold PASSED          [ 76%]
tests/test_metrics.py::test_front_hidden_eyes_is_unknown PASSED          [ 80%]
tests/test_metrics.py::test_front_turned_head_is_unknown PASSED          [ 85%]
tests/test_metrics.py::test_no_person_is_unknown PASSED                  [ 90%]
tests/test_metrics.py::test_side_mode_is_not_supported PASSED            [ 95%]
tests/test_session_integration.py::test_full_flow_on_photo SKIPPED (...) [100%]

======================== 20 passed, 1 skipped in 0.89s =========================

(② 출력 붙여 넣기)
```

### 팀원 B
```
(① 출력 붙여 넣기)
(② 출력 붙여 넣기)
```

### 막혔을 때

| 증상 | 해결 |
|---|---|
| `zsh: command not found: python3.12` | `brew install python@3.12` (Homebrew가 없으면 https://brew.sh 의 설치 명령 먼저) |
| `pip install` 중 gradio 버전 오류 | Python이 3.9라서 생긴다. `python3.12 -m venv .venv`로 가상환경을 다시 만든다 |
| `zsh: command not found: docker` | Docker Desktop 설치 후 앱을 한 번 실행한다 |
| 웹캠 화면이 검다 | 시스템 설정 → 개인정보 보호 및 보안 → 카메라에서 브라우저 허용 후 브라우저 재시작 |
| 명령 뒤에 `# 설명`을 붙였더니 오류 | zsh는 기본 설정에서 터미널에 입력한 `#`를 주석으로 보지 않는다. 명령만 붙여 넣는다 |
