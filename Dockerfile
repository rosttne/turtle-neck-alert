FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    POSTURE_DB=/app/data/posture.db \
    POSE_MODEL_DIR=/app/models

# OpenCV 실행 라이브러리 + 리포트 그래프용 한글 글꼴
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libgles2 libegl1 libglib2.0-0 fonts-nanum \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY posture ./posture
COPY tools ./tools
COPY app.py .

# 포즈 모델을 이미지 안에 미리 받아 둔다 (실행할 때 인터넷 불필요)
RUN python -m posture.pose --variant full

EXPOSE 7860
CMD ["python", "app.py"]
