# 거북목 알리미 (Turtle Neck Alert)

노트북 웹캠으로 자세를 실시간으로 확인하고, **내가 등록한 바른 자세보다 고개가 앞으로 나온 상태가 30초 이상 이어지면** 소리와 화면으로 알려 주는 오픈소스 프로그램입니다.

- 2026-2 오픈소스기초설계 10팀 프로젝트
- 사람의 관절을 찾는 AI는 **MediaPipe**(구글 오픈소스)를 쓰고, 거북목 판정·기준 자세 등록·화면·기록은 팀이 직접 구현했습니다.
- 영상은 저장하지 않고 1초마다 '바른 자세/거북목' 판정 결과만 기록합니다.

## 문제 정의

| 대상 사용자 | 불편 | 기존 방법의 한계 |
|---|---|---|
| 노트북으로 오래 공부·코딩하는 대학생 | 집중하면 고개가 화면 쪽으로 빠지는데 본인은 모른다 | 전용 기기가 필요하거나 모두에게 같은 기준을 쓴다 |

사용자 시나리오: [docs/문제정의_시나리오.md](docs/문제정의_시나리오.md)

## 작동 원리

```mermaid
flowchart LR
    CAM[웹캠] --> GR[Gradio<br/>브라우저 영상 전달]
    GR --> MP[MediaPipe Pose<br/>관절 33개 위치]
    MP --> M[거북목 지표 계산<br/>팀 구현]
    M --> J[개인 기준 비교 +<br/>30초 지속 판정<br/>팀 구현]
    J --> UI[알림 · 화면 표시<br/>OpenCV]
    J --> DB[(SQLite 기록)]
    DB --> R[하루 리포트]
```

노트북 웹캠(정면) 하나만 사용합니다.

| 보는 값 | 의미 | 거북목 판정 (기본값) |
|---|---|---|
| 얼굴 비율 = 눈꼬리 거리 ÷ 어깨 폭 | 고개만 화면 쪽으로 나오면 커짐 | 기준보다 8% 이상 커짐 |
| 목 높이 비율 = (어깨−눈 높이) ÷ 어깨 폭 | 고개를 떨구면 작아짐 | 기준보다 15% 이상 작아짐 |

판정 기준의 근거(CVA 50° 미만, 측정 오차 약 5°)와 정면 웹캠의 감지 한계는 [docs/거북목_판정기준.md](docs/거북목_판정기준.md)에 정리했습니다.

## 원본과 비교해 바꾼 것

원본 MediaPipe는 **관절 좌표만** 알려 줍니다. 팀이 추가·통합한 부분은 다음과 같습니다.

| 원본 MediaPipe | 팀 구현 |
|---|---|
| 이미지 1장 입력 | 브라우저 웹캠 실시간 스트리밍 (Gradio 통합) |
| 관절 33개 좌표 | 거리 변화에 강한 **거북목 지표** (노트북 웹캠 정면) |
| 기준 없음 | **개인 기준 자세 등록** (사용자별) |
| 판정 없음 | 평균 필터 + **30초 지속 규칙** + 자리 비움·고개 돌림 처리 |
| 기록 없음 | SQLite 기록, 하루 리포트, 즉시 알림 대비 알림 감소율 |

오픈소스 비교·선택 이유와 MediaPipe 저장소 구조 분석: [docs/오픈소스_분석.md](docs/오픈소스_분석.md)

## 설치와 실행 (macOS · zsh 기준)

아래 명령은 맥 기본 터미널(zsh)에 그대로 붙여 넣으면 됩니다. Linux에서도 같은 명령으로 실행됩니다.

### 방법 1: Docker (권장)

[Docker Desktop for Mac](https://www.docker.com/products/docker-desktop/)을 설치하고 실행한 뒤:

```zsh
docker compose up --build
```

브라우저에서 **http://localhost:7860** 에 접속합니다.
- 카메라 권한은 `localhost` 주소에서만 허용되니 다른 주소로 접속하지 마세요.
- 웹캠은 브라우저가 사용하므로 컨테이너에 카메라를 연결할 필요가 없습니다.
- Apple Silicon(M1~M4) 맥에서도 그대로 빌드됩니다. MediaPipe가 리눅스 ARM용 설치 파일을 제공합니다.

### 방법 2: 직접 실행 (Python 3.10 이상)

먼저 Python 버전을 확인합니다. 맥에 기본으로 있는 python3는 3.9라서 Gradio가 설치되지 않습니다.

```zsh
python3 --version
```

3.10보다 낮으면 [Homebrew](https://brew.sh)로 새 버전을 설치하고 `python3.12`를 사용하세요.

```zsh
brew install python@3.12
```

설치와 실행:

```zsh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

- 처음 실행할 때 포즈 모델(약 9MB)을 구글 공식 주소에서 `models/`로 자동으로 내려받습니다.
- 학교 방화벽 등으로 실패하면 오류 메시지에 나온 주소의 파일을 `models/`에 직접 저장하세요.
- 노트북이 느리면 가벼운 모델을 쓰세요: `POSE_MODEL_VARIANT=lite python app.py`
- 다음부터는 프로젝트 폴더에서 `source .venv/bin/activate` 후 `python app.py`만 하면 됩니다.

### 맥 카메라 권한

처음 웹캠을 켤 때 브라우저가 카메라 권한을 묻습니다. 허용했는데도 화면이 검으면 **시스템 설정 → 개인정보 보호 및 보안 → 카메라**에서 사용하는 브라우저(Chrome·Safari 등)를 켜고 브라우저를 다시 시작하세요. Chrome 사용을 권장합니다.

## 사용 방법

1. **사용자 이름**을 입력하고 Enter를 누릅니다.
2. 웹캠을 켜고 Record를 누른 뒤, 머리부터 양쪽 어깨까지 보이게 앉습니다.
3. 바르게 앉아 **기준 자세 등록 (5초)** 을 누릅니다.
4. 이후 거북목 자세가 30초 이어지면 알림이 울립니다. '설정'에서 민감도와 대기 시간을 바꿀 수 있습니다.
5. **오늘의 리포트** 탭에서 바른 자세 비율, 시간대별 기록, 알림 감소율을 봅니다.

## 재현·검증 도구

가상환경을 켠 상태(`source .venv/bin/activate`)에서 실행합니다. `photo.jpg`는 정면 상반신이 나온 본인 사진입니다.

| 하는 일 | 명령 | 결과 위치 |
|---|---|---|
| 원본 MediaPipe 그대로 실행 (재현) | `python tools/reproduce_mediapipe.py photo.jpg` | `results/reproduce/` |
| 처리 속도 측정 | `python tools/benchmark.py photo.jpg --variants lite full` | `results/benchmark.md` |
| 정면 카메라 감지 한계 계산 | `python tools/simulate_geometry.py --out docs/images/geometry.png` | `docs/images/` |
| 팀원 영상으로 정확도 측정 | `python tools/evaluate.py data/experiment --annotate` | `results/` |

실험 방법: [docs/검증실험_가이드.md](docs/검증실험_가이드.md)

### Linux 환경 실행 기록 (맥에서)

맥(macOS)은 Linux가 아니므로, Docker의 리눅스 컨테이너 안에서 테스트를 돌려 기록을 남깁니다.

```zsh
docker compose --profile check run --rm linux-check
```

컨테이너의 OS 정보(Debian), Python 버전, 테스트 결과가 출력됩니다. 원본 재현도 같은 컨테이너에서 돌릴 수 있습니다.

```zsh
docker compose --profile check run --rm linux-check python tools/reproduce_mediapipe.py tests/assets/person.jpg
```

GitHub에 올리면 GitHub Actions가 Ubuntu에서 테스트를 자동으로 돌리므로, 그 실행 기록도 Linux 실행 근거가 됩니다.

## 결과

팀원 2명이 노트북 웹캠으로 찍은 영상(평가 183프레임)으로 측정했습니다. 기본 민감도 1.2 기준이며, 상세는 [results/eval_front_20261206_084317.md](results/eval_front_20261206_084317.md)에 있습니다.

| 항목 | 개인 기준 (우리 방식) | 고정 기준 (모두 같은 기준) |
|---|---|---|
| 인식률 | 96.2% (176/183) | 96.2% (176/183) |
| 정확도 | **81.8%** (144/176) | 63.1% (111/176) |
| 거북목 검출률 | 72.1% (62/86) | 72.1% (62/86) |
| 오알림률 | **8.9%** (8/90) | 45.6% (41/90) |

- 처음 민감도 1.0에서는 개인 기준 정확도가 79.5%로 목표(80%)에 0.5%p 모자라, 민감도별 표를 보고 기본값을 1.2로 조정했습니다. 근거: [docs/거북목_판정기준.md](docs/거북목_판정기준.md)
- 같은 2명의 자료로 조정하고 평가했으므로, 더 많은 사람으로 확인하는 것은 앞으로의 과제입니다.

| 처리 속도 | 관절 추정 | 전체 처리 | 초당 5장 처리 시 CPU |
|---|---|---|---|
| 개발 환경 (클라우드 Ubuntu, CPU 2개) | 38 ms | 39 ms | 1코어의 약 19% |

## 테스트

```zsh
pip install -r requirements-dev.txt
pytest -v
```

지표 계산, 기준 자세 등록, 30초 판정(잠깐 숙임 무시, 자리 비움 초기화), 기록·리포트를 확인하는 테스트 20개가 있습니다. 정면 상반신 사진을 `tests/assets/person.jpg`에 넣으면 실제 모델로 전체 흐름을 확인하는 통합 테스트까지 21개가 실행됩니다. GitHub에 올리면 `.github/workflows/test.yml`이 자동으로 테스트합니다.

## 프로젝트 구조

```
README.md, LICENSE
app.py                  웹 화면 (Gradio)
posture/                소스 코드 (src)
  pose.py               MediaPipe 연결, 모델 자동 다운로드
  metrics.py            관절 좌표 → 거북목 지표 계산
  calibration.py        개인 기준 자세 등록
  judge.py              평균 필터, 30초 지속 판정
  session.py            카메라 점검 → 등록 → 측정 흐름
  overlay.py            영상 위 표시 (OpenCV)
  storage.py            기록 저장 (SQLite)
  report.py             하루 리포트
  config.py             판정 기본값
tools/                  재현·검증 도구
tests/                  pytest 테스트
Dockerfile, docker-compose.yml   실행 환경
results/                재현·속도·실험 결과
docs/                   문서
```

## 문서

| 문서 | 내용 |
|---|---|
| [평가기준_체크리스트](docs/평가기준_체크리스트.md) | 강의 평가 항목별 근거와 준비 상태 |
| [문제정의_시나리오](docs/문제정의_시나리오.md) | 대상 사용자, 문제, 사용자 시나리오 |
| [오픈소스_분석](docs/오픈소스_분석.md) | 대안 비교, 선택 이유, 저장소 구조, 원본 대비 변경점 |
| [거북목_판정기준](docs/거북목_판정기준.md) | CVA 기준, 판정 규칙, 정면 웹캠 감지 한계 |
| [실행계획](docs/실행계획.md) | 피드백 대응, 주차별 일정, 위험 요인 |
| [역할분담_협업](docs/역할분담_협업.md) | 2인 역할, GitHub 규칙, 이슈 목록, 릴리스 |
| [검증실험_가이드](docs/검증실험_가이드.md) | 정확도 실험 방법과 목표 |
| [오류해결_기록](docs/오류해결_기록.md) | 실패 → 원인 → 해결 기록 |
| [실행로그_Linux](docs/실행로그_Linux.md) | Linux(Ubuntu·Docker) 설치·테스트·재현 로그, 맥에서 기록하는 방법 |
| [발표_구성](docs/발표_구성.md) | 5장 구성, 라이브 시연 대본, 4가지 질문, 예상 질문 |
| [1분영상_콘티](docs/1분영상_콘티.md) | 발표용 1분 영상 장면 구성 |

## 오픈소스와 라이선스

| 구성요소 | 용도 | 라이선스 |
|---|---|---|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) + Pose Landmarker 모델 | 관절 위치 추정 | Apache-2.0 |
| [Gradio](https://github.com/gradio-app/gradio) | 웹 화면, 웹캠 스트리밍 | Apache-2.0 |
| [OpenCV](https://github.com/opencv/opencv) (MediaPipe와 함께 설치) | 영상 처리, 화면 표시 | Apache-2.0 |
| [NumPy](https://github.com/numpy/numpy) | 수치 계산 | BSD-3-Clause |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | 리포트 그래프 | Matplotlib License (PSF 기반) |
| SQLite (Python 내장 `sqlite3`) | 기록 저장 | Public Domain |
| [Docker](https://www.docker.com/) / python:3.12-slim 이미지 | 실행 환경 | Apache-2.0 / PSF |

이 프로젝트 코드는 MIT 라이선스입니다 ([LICENSE](LICENSE)).

## 참고 문헌

1. V. Bazarevsky 외, "BlazePose: On-device Real-time Body Pose Tracking," arXiv:2006.10204, 2020.
2. C. Lugaresi 외, "MediaPipe: A Framework for Building Perception Pipelines," arXiv:1906.08172, 2019.
3. T. Gallego-Izquierdo 외, "Psychometric Proprieties of a Mobile Application to Measure the Craniovertebral Angle," *IJERPH* 17(18):6521, 2020.
4. A. Carrasco-Uribarren 외, "A Computer Vision-Based Application for the Assessment of Head Posture," *Applied Sciences* 13(6):3910, 2023.
5. H. Lee, B. Oh, S.-C. Kim, "Recognition of Forward Head Posture Through 3D Human Pose Estimation With a Graph Convolutional Network," *JMIR Formative Research* 8:e55476, 2024.

## 한계

- 의학적 진단 도구가 아니라 자세 습관을 돕는 알림 도구입니다.
- 정면 웹캠은 고개를 화면 쪽으로 몇 cm 이상 내미는 변화(60cm 거리에서 약 4.4cm)를 감지합니다. 목 각도 몇 도 수준의 미세한 변화는 잡지 못합니다.
- 옆모습(측면) 촬영 방식도 시험했지만, 팀 테스트에서 노트북 웹캠으로 찍은 옆모습은 사람 인식에 실패했고 노트북을 옆에 두면 화면도 볼 수 없어 제외했습니다.
- 앉은 위치나 노트북 화면 각도를 크게 바꾸면 기준 자세를 다시 등록해야 합니다.
