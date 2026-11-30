"""Ubah ekspor Roboflow (format YOLO, kotak atau poligon) menjadi dataset klasifikasi.

Tiap objek di label dipotong dari fotonya lalu disimpan ke dataset/<split>/<kelas>/.
Pembagian train/valid/test bawaan Roboflow dipertahankan, karena folder train berisi
hasil augmentasi dan salinannya tidak boleh bocor ke data uji.

Untuk label poligon, piksel di luar poligon diganti abu-abu netral, jadi yang tersisa
hanya buah itu sendiri (tanpa daun atau buah tetangga).

Langkah:
  1. Unduh dataset dari Roboflow Universe dalam format YOLO lalu ekstrak
  2. python tools/prepare_dataset.py --src ..\\roboflow_export --out dataset

Pemetaan kelas asli -> 3 kelas jurnal:
  unripe -> mentah, semi_ripe -> cukup_matang, ripe -> matang
  overripe dan dry dilewati, kecuali memakai --overripe-as-matang.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_CROP = 32
PAD = 0.05
NEUTRAL = (180, 180, 180)
SPLITS = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def build_mapping(overripe_as_matang: bool) -> dict[str, str]:
    m = {
        "unripe": "mentah", "immature": "mentah", "inmadure": "mentah", "raw": "mentah",
        "semiripe": "cukup_matang", "semimature": "cukup_matang", "ripening": "cukup_matang",
        "ripe": "matang", "mature": "matang",
    }
    if overripe_as_matang:
        m["overripe"] = "matang"
    return m


def read_class_names(src: Path) -> list[str]:
    cfg = src / "data.yaml"
    if not cfg.exists():
        cfg = next(iter(src.rglob("data.yaml")), None)
    if cfg is None:
        raise SystemExit("data.yaml tidak ditemukan di folder ekspor.")
    names = yaml.safe_load(cfg.read_text(encoding="utf-8"))["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def parse_shape(values: list[float], iw: int, ih: int):
    """Kembalikan (titik poligon piksel atau None, kotak x0,y0,x1,y1 piksel)."""
    if len(values) == 4:                       # cx cy w h
        cx, cy, w, h = values
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        pts = None
    else:                                      # x1 y1 x2 y2 ...
        xs, ys = values[0::2], values[1::2]
        box = (min(xs), min(ys), max(xs), max(ys))
        pts = np.stack([np.array(xs) * iw, np.array(ys) * ih], axis=1).astype(np.int32)
    return pts, box


def gray_world(img: np.ndarray) -> np.ndarray:
    """White balance gray-world untuk seluruh foto (bukan per buah, supaya warna buah tidak ikut dinetralkan)."""
    mean = img.reshape(-1, 3).mean(axis=0)
    gain = np.clip(mean.mean() / np.maximum(mean, 1.0), 0.6, 1.6)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


META_FIELDS = ["split", "cls", "file", "width", "height", "area_px", "solidity", "border", "blur",
               "glare", "shadow"]


def quality_row(img: np.ndarray, pts: np.ndarray, box: tuple[int, int, int, int]) -> dict:
    """Ukuran kualitas satu buah dari fotonya (sebelum latar dinetralkan)."""
    ih, iw = img.shape[:2]
    x0, y0, x1, y1 = box
    mask = np.zeros((ih, iw), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    m = mask[y0:y1, x0:x1] > 0
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    area = float(cv2.contourArea(pts))
    hull = float(cv2.contourArea(cv2.convexHull(pts)))
    n = int(m.sum())
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    px, py = pts[:, 0], pts[:, 1]
    return {
        "width": int(px.max() - px.min()), "height": int(py.max() - py.min()),
        "area_px": round(area, 1), "solidity": round(area / hull, 4) if hull > 0 else 0.0,
        "border": int(px.min() <= 1 or py.min() <= 1 or px.max() >= iw - 2 or py.max() >= ih - 2),
        "blur": round(float(lap[m].var()), 2) if n else 0.0,
        "glare": round(float(((hsv[..., 2] >= 238) & (hsv[..., 1] <= 51))[m].mean()), 4) if n else 0.0,
        "shadow": round(float((hsv[..., 2] < 31)[m].mean()), 4) if n else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="folder hasil ekstrak ekspor Roboflow")
    ap.add_argument("--out", type=Path, default=Path("dataset"))
    ap.add_argument("--overripe-as-matang", action="store_true")
    ap.add_argument("--no-mask", action="store_true", help="jangan netralkan piksel di luar poligon")
    ap.add_argument("--white-balance", action="store_true",
                    help="white balance gray-world pada seluruh foto sebelum buah dipotong")
    a = ap.parse_args()

    names = read_class_names(a.src)
    mapping = build_mapping(a.overripe_as_matang)
    target = {i: mapping.get(norm(n)) for i, n in enumerate(names)}
    print("Pemetaan kelas:")
    for i, n in enumerate(names):
        print(f"  {n!r:>12} -> {target[i] or '(dilewati)'}")

    saved: Counter = Counter()
    meta: list[dict] = []
    for img_path in sorted(p for p in a.src.rglob("*") if p.suffix.lower() in IMAGE_EXT):
        split = SPLITS.get(img_path.parent.parent.name)
        label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        if split is None or not label_path.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if a.white_balance:
            img = gray_world(img)
        ih, iw = img.shape[:2]
        for n, line in enumerate(label_path.read_text().splitlines()):
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = target.get(int(float(parts[0])))
            if cls is None:
                continue
            pts, (bx0, by0, bx1, by1) = parse_shape([float(v) for v in parts[1:]], iw, ih)
            bw, bh = bx1 - bx0, by1 - by0
            x0 = int(max(0, (bx0 - PAD * bw) * iw)); x1 = int(min(iw, (bx1 + PAD * bw) * iw))
            y0 = int(max(0, (by0 - PAD * bh) * ih)); y1 = int(min(ih, (by1 + PAD * bh) * ih))
            if x1 - x0 < MIN_CROP or y1 - y0 < MIN_CROP:
                continue
            quality = quality_row(img, pts, (x0, y0, x1, y1)) if pts is not None else None
            crop = img[y0:y1, x0:x1].copy()
            if pts is not None and not a.no_mask:
                mask = np.zeros((ih, iw), np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                crop[mask[y0:y1, x0:x1] == 0] = NEUTRAL
            folder = a.out / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                stem = img_path.stem
                fname = f"{stem[:24]}_{stem[-8:]}_{n}.jpg"
                buf.tofile(str(folder / fname))
                saved[(split, cls)] += 1
                if quality is not None:
                    meta.append({"split": split, "cls": cls, "file": fname, **quality})

    if meta:
        with open(a.out / "meta.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=META_FIELDS)
            w.writeheader()
            w.writerows(meta)
        print(f"meta.csv ditulis ({len(meta)} baris: ukuran, kebulatan, tepi foto, ketajaman, kilap, bayangan)")
    print("Potongan tersimpan:")
    for split in ("train", "valid", "test"):
        row = {c: saved[(split, c)] for c in ("mentah", "cukup_matang", "matang")}
        print(f"  {split:>5}: {row}")
    if not saved:
        print("Tidak ada potongan tersimpan. Periksa struktur folder (images/ dan labels/) dan nama kelas.")


if __name__ == "__main__":
    main()
