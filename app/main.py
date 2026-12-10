"""API dan web Kopi Matang (FastAPI)."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .detector import classify_instances, load_detector, summarize
from .features import (FEATURE_NAMES, HIST_BINS, PROFILES, PROFILE_JURNAL, ImageError, NoFruitError,
                       decode_image, extract_features, resize_max)
from .model import LABEL_NAMES, RipenessModel, model_filename

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("KOPI_MODEL_DIR", BASE_DIR))
STATIC_DIR = BASE_DIR / "static"
MAX_BYTES = 5 * 1024 * 1024
DEFAULT_PROFILE = PROFILE_JURNAL  # varian yang dipakai bila permintaan tidak menyebut mode


class PredictResponse(BaseModel):
    mode: str
    label: str | None
    label_name: str
    confidence: float
    votes: dict[str, int]
    k: int
    unknown: bool
    mean_rgb: list[int]
    mean_hsv: list[float]
    pixels: int
    features: dict[str, float]            # fitur yang dimasukkan ke model (sesuai varian)
    histogram: dict[str, list[float]]     # sebaran nilai piksel buah per kanal r, g, b, h, s, v (rentang 0-1)
    bins: int


class FruitOut(BaseModel):
    box: list[float]
    polygon: list[list[float]]
    score: float
    label: str | None
    label_name: str
    confidence: float
    votes: dict[str, int]
    unknown: bool
    mean_rgb: list[int]


class DetectResponse(BaseModel):
    mode: str
    width: int
    height: int
    total: int
    summary: dict[str, int]
    fruits: list[FruitOut]


def load_models() -> dict[str, RipenessModel]:
    models = {}
    for profile in PROFILES:
        path = MODEL_DIR / model_filename(profile)
        if path.exists():
            models[profile] = RipenessModel.load(path)
    return models


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_models()
    # Mode tandan dinonaktifkan secara default. Aktifkan dengan KOPI_ENABLE_DETECTOR=1 (lihat README).
    enabled = os.environ.get("KOPI_ENABLE_DETECTOR", "").lower() in ("1", "true", "yes")
    app.state.detector = load_detector(MODEL_DIR / "detector.pt") if enabled else None
    yield


app = FastAPI(title="Kopi Matang", lifespan=lifespan)

# Halaman web di GitHub Pages memanggil API dari domain lain, jadi CORS perlu diizinkan.
# Default: semua asal ("*"). Batasi dengan KOPI_CORS_ORIGINS, misalnya "https://namaanda.github.io".
CORS_ORIGINS = [o.strip() for o in (os.environ.get("KOPI_CORS_ORIGINS") or "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def no_cache_static(request, call_next):
    """Berkas statis selalu divalidasi ulang, supaya perubahan antarmuka langsung terlihat."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/api/health")
def health():
    models: dict[str, RipenessModel] = app.state.models
    if not models:
        return {"model_loaded": False, "message": "Model belum dilatih. Jalankan train.py."}
    default_mode = _default_mode(models)
    return {
        "model_loaded": True,
        "default_mode": default_mode,
        **models[default_mode].meta,
        "models": {p: m.meta for p, m in models.items()},
        "detector": app.state.detector is not None,
    }


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@app.get("/api/info")
def info():
    """Metrik pelatihan (dari metrics_*.json dan detector_metrics.json) untuk halaman Metode dan Dataset."""
    models = {}
    for profile in PROFILES:
        data = _read_json(MODEL_DIR / f"metrics_{profile}.json")
        if data:
            models[profile] = data
    detector = _read_json(MODEL_DIR / "detector_metrics.json") if app.state.detector is not None else None
    return {"models": models, "detector": detector}


def _default_mode(models: dict[str, RipenessModel]) -> str:
    """Varian default aplikasi adalah Jurnal; bila modelnya belum ada, pakai yang tersedia."""
    return DEFAULT_PROFILE if DEFAULT_PROFILE in models else next(iter(models))


def _pick_model(mode: str | None) -> tuple[str, RipenessModel]:
    models: dict[str, RipenessModel] = app.state.models
    if not models:
        raise HTTPException(503, "Model belum dilatih. Jalankan train.py.")
    mode = mode or _default_mode(models)
    model = models.get(mode)
    if model is None:
        raise HTTPException(400, f"Mode '{mode}' belum dilatih. Tersedia: {', '.join(models)}.")
    return mode, model


def _read_upload(file: UploadFile) -> bytes:
    ctype = (file.content_type or "").lower()
    # Klien non-browser sering mengirim octet-stream; isi file tetap divalidasi saat didekode.
    if not (ctype.startswith("image/") or ctype in ("", "application/octet-stream")):
        raise HTTPException(415, "Unggah file gambar (JPG atau PNG).")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Foto lebih dari 5 MB. Pilih foto yang lebih kecil.")
    return data


@app.post("/api/detect", response_model=DetectResponse)
def detect(file: UploadFile = File(...), mode: str | None = Query(None)):
    mode, model = _pick_model(mode)
    detector = app.state.detector
    if detector is None:
        raise HTTPException(503, "Mode tandan tidak aktif. Lihat README untuk cara mengaktifkannya.")
    try:
        img = resize_max(decode_image(_read_upload(file)), 1280)
    except ImageError as e:
        raise HTTPException(400, str(e))
    fruits = classify_instances(img, detector.detect(img), model)
    if not fruits:
        raise HTTPException(422, "Tidak ada buah yang terdeteksi. Foto lebih dekat di cahaya alami.")
    h, w = img.shape[:2]
    return DetectResponse(mode=mode, width=w, height=h, total=len(fruits),
                          summary=summarize(fruits), fruits=fruits)


@app.post("/api/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...), mode: str | None = Query(None)):
    mode, model = _pick_model(mode)
    data = _read_upload(file)
    try:
        feats = extract_features(decode_image(data), model.profile)
    except ImageError as e:
        raise HTTPException(400, str(e))
    except NoFruitError as e:
        raise HTTPException(422, str(e))

    pred = model.predict(feats.vector)
    return PredictResponse(
        mode=mode,
        label=pred.label,
        label_name=LABEL_NAMES.get(pred.label, "Tidak dikenali"),
        confidence=round(pred.confidence, 3),
        votes=pred.votes,
        k=model.k,
        unknown=pred.unknown,
        mean_rgb=list(feats.mean_rgb),
        mean_hsv=list(feats.mean_hsv),
        pixels=feats.pixels,
        features={n: round(float(v), 4) for n, v in zip(FEATURE_NAMES[model.profile], feats.vector)},
        histogram=feats.histogram,
        bins=HIST_BINS,
    )


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
