"""Ekstraksi fitur warna dari foto buah kopi.

Dua profil:
  standar : mask HSV, 12 fitur (rata-rata dan simpangan baku RGB, S, V, hue sin/cos), PCA 95% varians
  jurnal  : meniru Raysyah dkk. 2021: grayscale -> Otsu -> morfologi, fitur RGB, HSV, dan Area,
            PCA 2 komponen
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PROFILE_STANDAR = "standar"
PROFILE_JURNAL = "jurnal"
# Profil percobaan (tidak disajikan API): jurnal, tetapi piksel kilap putih dan bayangan pekat diabaikan.
PROFILE_JURNAL_TRIM = "jurnal_trim"
PROFILES = (PROFILE_STANDAR, PROFILE_JURNAL)
EXPERIMENT_PROFILES = (*PROFILES, PROFILE_JURNAL_TRIM)

MAX_SIDE = 200
MIN_FRUIT_FRACTION = 0.02
MIN_FRUIT_PIXELS = 50
HIST_BINS = 32  # jumlah tiang pada grafik sebaran intensitas R, G, B
SAT_MIN = 60   # skala 0-255
VAL_MIN = 40   # skala 0-255

FEATURE_NAMES = {
    PROFILE_STANDAR: [
        "r_mean", "r_std", "g_mean", "g_std", "b_mean", "b_std",
        "hue_sin", "hue_cos", "s_mean", "s_std", "v_mean", "v_std",
    ],
    PROFILE_JURNAL: ["r_mean", "g_mean", "b_mean", "h_mean", "s_mean", "v_mean", "area"],
    PROFILE_JURNAL_TRIM: ["r_mean", "g_mean", "b_mean", "h_mean", "s_mean", "v_mean", "area"],
}


class ImageError(ValueError):
    """File bukan gambar yang bisa dibaca."""


class NoFruitError(ValueError):
    """Tidak ada buah yang terdeteksi di foto."""


@dataclass
class FeatureResult:
    vector: np.ndarray
    mean_rgb: tuple[int, int, int]
    mean_hsv: tuple[float, float, float]  # derajat, persen, persen
    pixels: int
    # Porsi piksel buah per tiang (rentang kanal dibagi HIST_BINS), untuk kanal "r", "g", "b", "h", "s", "v".
    histogram: dict[str, list[float]] = field(default_factory=dict)


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageError("File bukan gambar yang valid.")
    return img


def resize_max(img: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _largest_blob(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(mask.shape, dtype=bool)
    biggest = max(contours, key=cv2.contourArea)
    out = np.zeros_like(mask)
    cv2.drawContours(out, [biggest], -1, 255, thickness=cv2.FILLED)
    return out > 0


def fruit_mask(hsv: np.ndarray) -> np.ndarray:
    """Mask profil standar: piksel cukup jenuh dan terang, lalu gumpalan terbesar."""
    s, v = hsv[..., 1], hsv[..., 2]
    mask = ((s >= SAT_MIN) & (v >= VAL_MIN)).astype(np.uint8) * 255
    return _largest_blob(mask)


def otsu_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Mask profil jurnal: grayscale, ambang Otsu, morfologi.

    Jurnal mengganti latar secara manual, jadi objek mudah dipisahkan. Di sini sisi mana yang
    objek ditentukan dari tepi gambar: sisi yang menyentuh tepi dianggap latar.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
    if (border > 0).mean() > 0.5:
        binary = 255 - binary
    return _largest_blob(binary)


def extract_features(img_bgr: np.ndarray, profile: str = PROFILE_STANDAR) -> FeatureResult:
    if profile not in EXPERIMENT_PROFILES:
        raise ValueError(f"Profil tidak dikenal: {profile}")
    img = resize_max(img_bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = fruit_mask(hsv) if profile == PROFILE_STANDAR else otsu_mask(img)
    n = int(mask.sum())
    if n < max(MIN_FRUIT_PIXELS, MIN_FRUIT_FRACTION * mask.size):
        raise NoFruitError("Buah tidak terlihat jelas. Foto lebih dekat di cahaya alami.")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[mask].astype(np.float32) / 255.0
    hue = hsv[..., 0][mask].astype(np.float32) * 2.0           # derajat 0-358
    sat = hsv[..., 1][mask].astype(np.float32) / 255.0
    val = hsv[..., 2][mask].astype(np.float32) / 255.0

    if profile == PROFILE_JURNAL_TRIM:
        # Abaikan kilap putih (terang dan pucat) dan bayangan pekat di dalam buah.
        keep = (val >= 0.12) & ~((val >= 0.93) & (sat <= 0.2))
        if keep.sum() >= 30:
            rgb, hue, sat, val = rgb[keep], hue[keep], sat[keep], val[keep]

    # Hue melingkar: merah ada di sekitar 0 dan 360 derajat.
    rad = np.deg2rad(hue)
    hue_sin, hue_cos = float(np.sin(rad).mean()), float(np.cos(rad).mean())
    hue_mean = float((np.degrees(np.arctan2(hue_sin, hue_cos)) + 360.0) % 360.0)

    if profile == PROFILE_STANDAR:
        vector = np.array([
            rgb[:, 0].mean(), rgb[:, 0].std(),
            rgb[:, 1].mean(), rgb[:, 1].std(),
            rgb[:, 2].mean(), rgb[:, 2].std(),
            hue_sin, hue_cos,
            sat.mean(), sat.std(),
            val.mean(), val.std(),
        ], dtype=np.float64)
    else:
        vector = np.array([
            rgb[:, 0].mean(), rgb[:, 1].mean(), rgb[:, 2].mean(),
            hue_mean / 360.0, sat.mean(), val.mean(),
            n / mask.size,                                       # Area (porsi luas objek)
        ], dtype=np.float64)

    mean_rgb = tuple(int(round(c)) for c in rgb.mean(axis=0) * 255.0)
    mean_hsv = (round(hue_mean, 1), round(float(sat.mean()) * 100, 1), round(float(val.mean()) * 100, 1))
    # Semua kanal dinormalkan ke 0-1 dari rentangnya: R, G, B 0-255, H 0-360 derajat, S dan V 0-100%.
    channels = {"r": rgb[:, 0], "g": rgb[:, 1], "b": rgb[:, 2], "h": hue / 360.0, "s": sat, "v": val}
    histogram = {
        name: (np.histogram(values, bins=HIST_BINS, range=(0.0, 1.0))[0] / len(values)).round(4).tolist()
        for name, values in channels.items()
    }
    return FeatureResult(vector=vector, mean_rgb=mean_rgb, mean_hsv=mean_hsv, pixels=n, histogram=histogram)
