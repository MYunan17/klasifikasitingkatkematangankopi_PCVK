"""Siapkan dataset deteksi satu kelas ("buah") dari ekspor Roboflow format YOLO.

Semua kelas asli (unripe, semi_ripe, ripe, overripe, dry) digabung jadi satu kelas, karena
detektor hanya bertugas menemukan buah. Tingkat kematangannya diputuskan oleh KNN + PCA.

Folder train berisi 3 versi augmentasi tiap foto. Secara default hanya satu versi per foto
asli yang dipakai, supaya pelatihan jauh lebih cepat. Pakai --all-augmented untuk semuanya.

    python tools/prepare_detector_dataset.py --src C:\\kopi-data\\roboflow_export --out C:\\kopi-data\\detector
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def source_key(stem: str) -> str:
    """Nama foto asli (tanpa akhiran hash augmentasi Roboflow)."""
    return stem.split(".rf.")[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all-augmented", action="store_true")
    a = ap.parse_args()

    for split in SPLITS:
        src_img, src_lab = a.src / split / "images", a.src / split / "labels"
        if not src_img.is_dir():
            continue
        out_img, out_lab = a.out / split / "images", a.out / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lab.mkdir(parents=True, exist_ok=True)
        seen: set[str] = set()
        n_img = n_obj = 0
        for img in sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMAGE_EXT):
            key = source_key(img.stem)
            if split == "train" and not a.all_augmented:
                if key in seen:
                    continue
                seen.add(key)
            lab = src_lab / (img.stem + ".txt")
            if not lab.exists():
                continue
            lines = []
            for line in lab.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    lines.append("0 " + " ".join(parts[1:]))
            if not lines:
                continue
            shutil.copy2(img, out_img / img.name)
            (out_lab / lab.name).write_text("\n".join(lines) + "\n")
            n_img += 1
            n_obj += len(lines)
        print(f"{split:>5}: {n_img} gambar, {n_obj} buah")

    (a.out / "data.yaml").write_text(
        f"path: {a.out.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "names:\n  0: buah\n",
        encoding="utf-8",
    )
    print(f"data.yaml ditulis ke {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
