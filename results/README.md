# results/

재현·검증 결과를 모아 두는 폴더다. 평가 근거이므로 저장소에 올린다. 단, 얼굴이 나오는 그림은 `.gitignore`로 제외한다.

| 파일 | 만드는 명령 | 상태 |
|---|---|---|
| `benchmark.md` | `python tools/benchmark.py photo.jpg` | 개발 환경 결과 있음 · 팀원 노트북 결과 추가 |
| `reproduce/reproduce_log.md`, `*_landmarks.csv` | `python tools/reproduce_mediapipe.py photo.jpg` | 11주차 |
| `eval_front_*.md`, `eval_side_*.md`, `*.csv` | `python tools/evaluate.py data/experiment --mode front` | 12주차 |
