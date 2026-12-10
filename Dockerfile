# Server API Kopi Matang (FastAPI). Dipakai oleh Render (render.yaml) dan layanan lain yang mendukung Docker.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY static ./static
COPY model.joblib model_jurnal.joblib metrics_standar.json metrics_jurnal.json ./

EXPOSE 8000
# Render dan beberapa layanan lain memberi port lewat variabel PORT.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
