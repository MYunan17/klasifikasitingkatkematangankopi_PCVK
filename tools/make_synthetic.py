"""Buat dataset SINTETIS (elips berwarna) supaya alur latih dan API bisa dicoba tanpa dataset asli.

Hasil akurasi dari data ini tidak mewakili foto kopi sungguhan. Ganti dengan dataset asli
(lihat tools/prepare_dataset.py) sebelum dipakai serius.

    python tools/make_synthetic.py --out dataset --per-class 60
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

# (rata-rata hue OpenCV 0-179, simpangan baku hue)
CLASS_HUE = {
    "mentah": (42.0, 5.0),        # hijau
    "cukup_matang": (17.0, 5.0),  # kuning-oranye
    "matang": (2.0, 3.0),         # merah (melingkar di sekitar 0)
}


def make_image(cls: str, rng: np.random.Generator, size: int = 224) -> np.ndarray:
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2 + rng.uniform(-14, 14), h / 2 + rng.uniform(-14, 14)
    ax, ay = rng.uniform(55, 80), rng.uniform(60, 85)
    d = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2
    inside = d <= 1.0

    hsv = np.zeros((h, w, 3), np.float32)
    hsv[..., 0] = rng.uniform(0, 180)
    hsv[..., 1] = rng.uniform(0, 25)           # latar hampir abu-abu
    hsv[..., 2] = rng.uniform(150, 235)

    mean, sd = CLASS_HUE[cls]
    hue = (mean + rng.normal(0, sd)) % 180
    sat = float(np.clip(rng.normal(190, 25), 110, 255))
    val = float(np.clip(rng.normal(185, 25), 110, 240))

    shade = 1.0 - 0.35 * np.clip(d, 0, 1)
    glare = 45.0 * np.exp(-(((xx - (cx - 0.3 * ax)) ** 2 + (yy - (cy - 0.35 * ay)) ** 2) / (2 * (0.18 * ax) ** 2)))
    hue_noise = rng.normal(0, 1.2, size=(h, w))
    hsv[..., 0] = np.where(inside, (hue + hue_noise) % 180, hsv[..., 0])
    hsv[..., 1] = np.where(inside, np.clip(sat * (1 + 0.1 * d), 0, 255), hsv[..., 1])
    hsv[..., 2] = np.where(inside, np.clip(val * shade + glare, 0, 255), hsv[..., 2])

    hsv[..., 1:] += rng.normal(0, 4, size=(h, w, 2))
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    hsv[..., 0] = np.minimum(hsv[..., 0], 179)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.GaussianBlur(bgr, (3, 3), 0)


def generate(out_dir: Path, per_class: int = 60, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / ".synthetic").write_text("data sintetis\n", encoding="utf-8")
    for cls in CLASS_HUE:
        folder = Path(out_dir) / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            ok, buf = cv2.imencode(".jpg", make_image(cls, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError("Gagal menyandikan gambar")
            buf.tofile(str(folder / f"{cls}_{i:03d}.jpg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("dataset"))
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    generate(a.out, a.per_class, a.seed)
    print(f"Dataset sintetis dibuat di {a.out} ({a.per_class} gambar per kelas)")
