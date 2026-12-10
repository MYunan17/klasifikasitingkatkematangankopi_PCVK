"""Latih model KNN + PCA dari dataset/<kelas>/*.jpg (atau dataset/{train,valid,test}/<kelas>/).

Pemakaian:
    python train.py                         # keduanya (default), dengan tabel perbandingan
    python train.py --profile jurnal        # meniru jurnal  -> model_jurnal.joblib (varian default aplikasi)
    python train.py --profile standar       # profil standar -> model.joblib
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from app.features import PROFILES, ImageError, NoFruitError, extract_features
from app.model import CLASSES, fit_model, model_filename

BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset(data_dir: Path, profiles=PROFILES):
    """Baca gambar sekali, ambil fitur tiap profil. Gambar dilewati bila gagal di profil mana pun."""
    feats = {p: [] for p in profiles}
    y, skipped = [], 0
    for cls in CLASSES:
        folder = data_dir / cls
        if not folder.is_dir():
            raise SystemExit(f"Folder kelas tidak ditemukan: {folder}")
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_EXT:
                continue
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                skipped += 1
                continue
            try:
                vecs = {p: extract_features(img, p).vector for p in profiles}
            except (ImageError, NoFruitError):
                skipped += 1
                continue
            for p in profiles:
                feats[p].append(vecs[p])
            y.append(cls)
    return {p: np.array(v) for p, v in feats.items()}, np.array(y), skipped


def cap_indices(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Indeks paling banyak `cap` sampel acak per kelas, supaya KNN tidak condong ke kelas terbesar."""
    if cap <= 0:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    keep = []
    for c in CLASSES:
        idx = np.flatnonzero(y == c)
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def train(data_dir: Path, out_dir: Path, profiles=("standar",), k: int = 3, test_size: float = 1 / 3,
          seed: int = 42, variance: float = 0.95, max_per_class: int = 1500) -> dict[str, dict]:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    profiles = tuple(profiles)

    if (data_dir / "train").is_dir():
        # Pembagian bawaan (train/valid/test): folder train berisi hasil augmentasi,
        # jadi data uji harus berasal dari folder lain agar tidak bocor.
        Xtr, y_tr, sk = load_dataset(data_dir / "train", profiles)
        held = [load_dataset(data_dir / s, profiles) for s in ("valid", "test") if (data_dir / s).is_dir()]
        if not held:
            raise SystemExit("Folder valid atau test tidak ditemukan di dataset.")
        Xte = {p: np.vstack([h[0][p] for h in held]) for p in profiles}
        y_te = np.concatenate([h[1] for h in held])
        skipped = sk + sum(h[2] for h in held)
    else:
        X, y, skipped = load_dataset(data_dir, profiles)
        if not len(y) or min(Counter(y.tolist()).get(c, 0) for c in CLASSES) < 6:
            raise SystemExit(f"Data terlalu sedikit (minimal 6 gambar per kelas): {dict(Counter(y.tolist()))}")
        tr_i, te_i = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
        Xtr = {p: X[p][tr_i] for p in profiles}
        Xte = {p: X[p][te_i] for p in profiles}
        y_tr, y_te = y[tr_i], y[te_i]

    y_all = np.concatenate([y_tr, y_te])
    counts = Counter(y_all.tolist())
    fit_tr = cap_indices(y_tr, max_per_class, seed)
    fit_all = cap_indices(y_all, max_per_class, seed)

    results = {}
    for p in profiles:
        probe = fit_model(Xtr[p][fit_tr], y_tr[fit_tr], k=k, variance=variance, profile=p)
        pred = probe.pipeline.predict(Xte[p])
        accuracy = float(accuracy_score(y_te, pred))
        balanced = float(balanced_accuracy_score(y_te, pred))
        cm = confusion_matrix(y_te, pred, labels=CLASSES)
        recall = (cm.diagonal() / np.maximum(cm.sum(axis=1), 1)).tolist()

        # Model akhir dilatih ulang dengan seluruh data.
        X_all = np.vstack([Xtr[p], Xte[p]])
        final = fit_model(X_all[fit_all], y_all[fit_all], k=k, variance=variance, profile=p)
        final.meta.update({
            "test_accuracy": round(balanced, 4),      # rata-rata recall per kelas
            "plain_accuracy": round(accuracy, 4),
            "max_per_class": max_per_class,
            "n_train_eval": int(len(fit_tr)),
            "n_test_eval": int(len(y_te)),
            "class_counts": {c: int(counts.get(c, 0)) for c in CLASSES},
            "synthetic": (data_dir / ".synthetic").exists(),
        })
        out_dir.mkdir(parents=True, exist_ok=True)
        final.save(out_dir / model_filename(p))

        metrics = {
            "profile": p,
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "recall": dict(zip(CLASSES, recall)),
            "confusion_matrix": cm.tolist(),
            "labels": CLASSES,
            "skipped_images": skipped,
            **final.meta,
        }
        (out_dir / f"metrics_{p}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        results[p] = metrics
    return results


def print_report(m: dict) -> None:
    print(f"--- Profil {m['profile']} ---")
    print(f"PCA        : {m['n_components']} komponen, varians {m['explained_variance']:.1%}")
    print(f"Akurasi uji: {m['accuracy']:.2%} biasa, {m['balanced_accuracy']:.2%} rata-rata per kelas ({m['n_test_eval']} data uji)")
    print("Confusion matrix (baris = asli, kolom = prediksi):")
    print("            " + "  ".join(f"{c:>12}" for c in CLASSES))
    for c, row in zip(CLASSES, m["confusion_matrix"]):
        print(f"{c:>12}" + "  ".join(f"{v:>12}" for v in row))
    print("Recall     : " + ", ".join(f"{c} {r:.0%}" for c, r in m["recall"].items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=BASE_DIR / "dataset")
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR)
    ap.add_argument("--profile", choices=[*PROFILES, "both"], default="both")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--test-size", type=float, default=1 / 3)
    ap.add_argument("--variance", type=float, default=0.95, help="porsi varians PCA (profil standar)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-class", type=int, default=1500,
                    help="batas sampel latih per kelas untuk menyeimbangkan data (0 = tanpa batas)")
    a = ap.parse_args()

    profiles = PROFILES if a.profile == "both" else (a.profile,)
    res = train(a.data, a.out_dir, profiles=profiles, k=a.k, test_size=a.test_size, seed=a.seed,
                variance=a.variance, max_per_class=a.max_per_class)
    first = next(iter(res.values()))
    print(f"Data       : {first['class_counts']} (dilewati: {first['skipped_images']})")
    print(f"Dipakai    : maks {first['max_per_class']} sampel latih per kelas, K = {first['k']}")
    for m in res.values():
        print_report(m)
    if len(res) > 1:
        print("\nPerbandingan:")
        print(f"{'profil':<8} {'komp':>4} {'akurasi':>8} {'rata2/kelas':>12}  recall mentah / cukup / matang")
        for p, m in res.items():
            r = m["recall"]
            print(f"{p:<8} {m['n_components']:>4} {m['accuracy']:>8.2%} {m['balanced_accuracy']:>12.2%}  "
                  f"{r['mentah']:.0%} / {r['cukup_matang']:.0%} / {r['matang']:.0%}")
    print(f"Model disimpan di {a.out_dir}")


if __name__ == "__main__":
    main()
