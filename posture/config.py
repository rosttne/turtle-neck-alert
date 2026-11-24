"""판정에 쓰이는 기본값을 한곳에 모은 설정 파일.

숫자의 근거는 docs/거북목_판정기준.md 에 정리되어 있다.
검증 실험(tools/evaluate.py) 결과에 따라 이 값들을 조정한다.
"""

from dataclasses import dataclass

# MediaPipe Pose 랜드마크 번호 (33개 중 이 프로젝트가 쓰는 것만)
NOSE = 0
LEFT_EYE, RIGHT_EYE = 2, 5
LEFT_EYE_OUTER, RIGHT_EYE_OUTER = 3, 6
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

FRONT = "front"  # 노트북 웹캠처럼 정면에서 찍는 경우
SIDE = "side"    # 휴대폰·외장 웹캠을 옆에 두고 찍는 경우
MODES = (FRONT, SIDE)

GOOD, BAD, UNKNOWN = "good", "bad", "unknown"


@dataclass
class Settings:
    # --- 시간 규칙 ---
    hold_sec: float = 30.0        # 나쁜 자세가 이 시간 이상 이어지면 알림
    recover_sec: float = 3.0      # 바른 자세가 이 시간 이상 유지되어야 타이머를 초기화
    lost_reset_sec: float = 5.0   # 사람이 이 시간 이상 안 보이면 타이머 초기화
    repeat_sec: float = 60.0      # 계속 나쁜 자세면 이 간격으로 다시 알림

    # --- 기준 자세 등록 ---
    calib_sec: float = 5.0        # 등록에 쓰는 시간
    calib_min_frames: int = 10    # 이 수 이상 정상 프레임이 모여야 등록 성공
    calib_max_cv: float = 0.08    # 정면 지표의 흔들림(변동계수) 허용치
    calib_max_angle_std: float = 4.0  # 측면 각도의 흔들림(표준편차, 도) 허용치

    # --- 판정 허용 폭 (기준 자세 대비) ---
    front_face_tol: float = 0.08  # 얼굴 폭/어깨 폭 비율이 8% 커지면 점수 1.0 (60cm 거리에서 머리 약 4.4cm 앞으로)
    front_neck_tol: float = 0.15  # 목 높이/어깨 폭 비율이 15% 줄면 점수 1.0
    side_angle_tol: float = 8.0   # 측면 목 각도가 8° 줄면 점수 1.0 (측정 오차 약 5°보다 크게)
    sensitivity: float = 1.0      # 1보다 크면 더 예민하게, 작으면 더 너그럽게

    # --- 프레임 판정 ---
    bad_on: float = 1.0           # 점수가 이 값 이상이면 나쁜 자세
    good_off: float = 0.7         # 점수가 이 값 이하로 내려와야 바른 자세로 복귀 (깜빡임 방지)
    min_visibility: float = 0.5   # 귀·어깨가 이 정도 이상 보여야 판정
    max_yaw: float = 0.25         # 정면 모드에서 고개를 이만큼 이상 돌리면 판정 보류
    ema_alpha: float = 0.35       # 지표 흔들림을 줄이는 평균 필터 강도
    camera_shift_ratio: float = 0.35  # 어깨 폭이 기준보다 35% 이상 달라지면 위치 변경 경고
    camera_shift_sec: float = 10.0

    # --- 기타 ---
    sample_interval_sec: float = 1.0  # 기록은 1초에 한 번만 저장
    max_width: int = 640              # 처리 속도를 위해 이 폭으로 줄여서 분석

    def tol_scale(self) -> float:
        """민감도가 높을수록 허용 폭을 좁힌다."""
        return 1.0 / max(self.sensitivity, 0.1)
