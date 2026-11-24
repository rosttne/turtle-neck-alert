"""실제 MediaPipe 모델로 사진 한 장을 처리해 보는 통합 테스트.

정면을 보고 바르게 앉은 본인 사진을 tests/assets/person.jpg 로 저장하면 실행된다.
(얼굴 사진이므로 저장소에 올리지 않도록 .gitignore에 포함되어 있다.)
사진이나 모델 파일이 없으면 건너뛴다.
"""

import os
from pathlib import Path

import cv2
import pytest

from posture.config import FRONT
from posture.session import CALIBRATING, MONITORING, Session
from posture.storage import Storage

ASSET = Path(os.environ.get("TEST_PERSON_IMAGE", Path(__file__).parent / "assets" / "person.jpg"))


@pytest.fixture(scope="module")
def estimator():
    if not ASSET.exists():
        pytest.skip(f"테스트 사진 없음: {ASSET}")
    from posture.pose import PoseEstimator

    try:
        est = PoseEstimator()
    except RuntimeError as exc:
        pytest.skip(f"포즈 모델 없음: {exc}")
    yield est
    est.close()


def test_full_flow_on_photo(estimator, tmp_path):
    rgb = cv2.cvtColor(cv2.imread(str(ASSET)), cv2.COLOR_BGR2RGB)
    sess = Session(estimator, Storage(tmp_path / "s.db"))
    sess.select("테스트", FRONT)

    _, view = sess.process(rgb, 0.0)
    assert view.title == "카메라 준비 완료", view.tips

    sess.start_calibration(0.0)
    assert sess.phase == CALIBRATING
    t = 0.0
    while sess.phase == CALIBRATING:
        t += 0.2
        image, view = sess.process(rgb, t)
    assert sess.phase == MONITORING, view.detail
    assert image.shape[2] == 3

    _, view = sess.process(rgb, t + 0.2)
    assert view.state == "good"

    # 같은 사용자를 다시 고르면 저장된 기준 자세를 불러온다
    sess2 = Session(estimator, sess.db)
    sess2.select("테스트", FRONT)
    assert sess2.phase == MONITORING
