"""Mode tandan: deteksi tiap buah (YOLO segmentasi), lalu klasifikasikan satu per satu dengan KNN + PCA.

Tiap buah dipotong sesuai bentuk maskernya dan piksel di luar buah diganti abu-abu netral,
persis seperti saat data latih disiapkan (tools/prepare_dataset.py).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .features import NoFruitError, extract_features
from .model import CLASSES, LABEL_NAMES, RipenessModel

NEUTRAL = (180, 180, 180)
PAD = 0.05
MIN_CROP = 32
MAX_FRUITS = 60
MAX_POLY_POINTS = 48


class Detector:
    """Pembungkus model YOLO. Paket ultralytics hanya dimuat bila detektor dipakai."""

    def __init__(self, path: Path | str, conf: float = 0.25, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.conf = conf
        self.device = device
        # Pemanasan: panggilan pertama memuat model ke GPU dan lambat, jadi lakukan saat server mulai.
        self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=640, device=device, verbose=False)

    def detect(self, img_bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Kembalikan daftar (poligon piksel Nx2, skor) untuk tiap buah."""
        res = self.model.predict(img_bgr, conf=self.conf, imgsz=640, device=self.device, verbose=False)[0]
        if res.masks is None or len(res.masks.xy) == 0:
            return []
        scores = res.boxes.conf.cpu().numpy()
        return [(np.asarray(xy, dtype=np.float32), float(s)) for xy, s in zip(res.masks.xy, scores) if len(xy) >= 3]


def crop_instance(img: np.ndarray, poly: np.ndarray, pad: float = PAD) -> np.ndarray | None:
    """Potong buah dari foto dan netralkan piksel di luar poligon. None bila terlalu kecil."""
    ih, iw = img.shape[:2]
    pts = np.round(poly).astype(np.int32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = max(0, int(x0 - pad * bw)), min(iw, int(x1 + pad * bw))
    y0, y1 = max(0, int(y0 - pad * bh)), min(ih, int(y1 + pad * bh))
    if x1 - x0 < MIN_CROP or y1 - y0 < MIN_CROP:
        return None
    crop = img[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts - np.array([x0, y0], dtype=np.int32)], 255)
    crop[mask == 0] = NEUTRAL
    return crop


def _simplify(poly: np.ndarray, w: int, h: int) -> list[list[float]]:
    """Poligon ternormalisasi 0-1, disederhanakan supaya balasan JSON kecil."""
    pts = poly.reshape(-1, 1, 2).astype(np.float32)
    eps = 0.5
    approx = cv2.approxPolyDP(pts, eps, True)
    while len(approx) > MAX_POLY_POINTS:
        eps *= 1.5
        approx = cv2.approxPolyDP(pts, eps, True)
    approx = approx.reshape(-1, 2)
    return [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in approx]


def classify_instances(img: np.ndarray, detections: list[tuple[np.ndarray, float]],
                       model: RipenessModel) -> list[dict]:
    """Klasifikasikan tiap buah hasil deteksi. Urutan: skor deteksi tertinggi dulu."""
    h, w = img.shape[:2]
    out = []
    for poly, score in sorted(detections, key=lambda d: -d[1])[:MAX_FRUITS]:
        crop = crop_instance(img, poly)
        if crop is None:
            continue
        item = {
            "box": [round(float(poly[:, 0].min()) / w, 4), round(float(poly[:, 1].min()) / h, 4),
                    round(float(poly[:, 0].max()) / w, 4), round(float(poly[:, 1].max()) / h, 4)],
            "polygon": _simplify(poly, w, h),
            "score": round(score, 3),
            "label": None, "label_name": LABEL_NAMES.get(None, "Tidak dikenali"),
            "confidence": 0.0, "votes": {c: 0 for c in CLASSES}, "unknown": True, "mean_rgb": [0, 0, 0],
        }
        try:
            feats = extract_features(crop, model.profile)
        except NoFruitError:
            out.append(item)
            continue
        pred = model.predict(feats.vector)
        item.update({
            "label": pred.label,
            "label_name": LABEL_NAMES.get(pred.label, "Tidak dikenali"),
            "confidence": round(pred.confidence, 3),
            "votes": pred.votes,
            "unknown": pred.unknown,
            "mean_rgb": list(feats.mean_rgb),
        })
        out.append(item)
    return out


def summarize(fruits: list[dict]) -> dict[str, int]:
    s = {c: 0 for c in CLASSES}
    s["tidak_dikenali"] = 0
    for f in fruits:
        s[f["label"] if f["label"] else "tidak_dikenali"] += 1
    return s


def load_detector(path: Path | str) -> Detector | None:
    """None bila bobot belum ada atau paket ultralytics tidak terpasang."""
    if not Path(path).exists():
        return None
    try:
        return Detector(path)
    except ImportError:
        return None
