"""Percobaan pembersihan data untuk varian jurnal. Metodenya tetap persis jurnal:
segmentasi Otsu, fitur RGB + HSV + Area, PCA 2 komponen, KNN K = 3.

Yang diubah hanya datanya:
  - buang potongan buruk : kecil, bentuk bolong (tertutup buah lain), buram, banyak kilap.
                           HANYA untuk data latih. Data uji tidak dibersihkan supaya akurasinya jujur.
  - abaikan kilap/bayangan : piksel kilap putih dan bayangan pekat tidak ikut dihitung (profil jurnal_trim).
  - white balance foto     : gray-world pada seluruh foto sebelum buah dipotong (dataset_wb), untuk latih dan uji.

Semua kombinasi diuji pada data uji yang sama (valid + test), diulang beberapa acakan.

    python tools/jurnal_experiment.py --data C:\\kopi-data\\dataset --data-wb C:\\kopi-data\\dataset_wb
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix  # noqa: E402

from app.features import ImageError, NoFruitError, extract_features  # noqa: E402
from app.model import CLASSES, fit_model  # noqa: E402

PROFILES = ["jurnal", "jurnal_trim"]
SPLITS = ("train", "valid", "test")


def _job(args):
    path, profiles = args
    cv2.setNumThreads(1)
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return {p: extract_features(img, p).vector for p in profiles}
    except (ImageError, NoFruitError):
        return None


def load_variant(root: Path, workers: int, use_cache: bool = True) -> dict:
    cache = root.parent / f"cache_{root.name}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {"split": z["split"], "cls": z["cls"], "file": z["fname"], "X": {p: z[f"X_{p}"] for p in PROFILES}}
    items = []
    for split in SPLITS:
        for cls in CLASSES:
            for p in sorted((root / split / cls).glob("*.jpg")):
                items.append((split, cls, p.name, str(p)))
    print(f"  {root.name}: ekstraksi fitur {len(items)} potongan ({workers} proses)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, [(it[3], PROFILES) for it in items], chunksize=64))
    ok = [i for i, r in enumerate(res) if r is not None]
    out = {
        "split": np.array([items[i][0] for i in ok]),
        "cls": np.array([items[i][1] for i in ok]),
        "file": np.array([items[i][2] for i in ok]),
        "X": {p: np.array([res[i][p] for i in ok]) for p in PROFILES},
    }
    np.savez_compressed(cache, split=out["split"], cls=out["cls"], fname=out["file"],
                        **{f"X_{p}": out["X"][p] for p in PROFILES})
    return out


def read_meta(root: Path) -> dict:
    rows = {}
    with open(root / "meta.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["split"], r["cls"], r["file"])] = {
                "area_px": float(r["area_px"]), "solidity": float(r["solidity"]), "border": int(r["border"]),
                "blur": float(r["blur"]), "glare": float(r["glare"]),
            }
    return rows


def cap_indices(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = []
    for c in CLASSES:
        idx = np.flatnonzero(y == c)
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset biasa (berisi meta.csv)")
    ap.add_argument("--data-wb", type=Path, required=True, help="dataset dengan --white-balance")
    ap.add_argument("--out", type=Path, default=None, help="berkas JSON hasil (default: di sebelah --data)")
    ap.add_argument("--max-per-class", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--min-area", type=float, default=1500, help="luas poligon minimum (piksel pada foto 640)")
    ap.add_argument("--min-solidity", type=float, default=0.85, help="luas / luas cembung; rendah = bolong")
    ap.add_argument("--min-blur", type=float, default=10, help="varian Laplacian minimum di dalam buah")
    ap.add_argument("--max-glare", type=float, default=0.15, help="porsi piksel kilap maksimum")
    ap.add_argument("--drop-border", action="store_true",
                    help="buang juga buah yang menyentuh tepi foto (default: dipertahankan)")
    a = ap.parse_args()

    print("Memuat fitur...")
    raw = load_variant(a.data, a.workers, not a.no_cache)
    wb = load_variant(a.data_wb, a.workers, not a.no_cache)
    meta = read_meta(a.data)

    def keyset(d, splits):
        return {(s, c, f) for s, c, f in zip(d["split"], d["cls"], d["file"]) if s in splits}

    test_keys = keyset(raw, ("valid", "test")) & keyset(wb, ("valid", "test"))
    train_keys = keyset(raw, ("train",)) & keyset(wb, ("train",))

    def good(key) -> bool:
        m = meta.get(key)
        return (m is not None and m["area_px"] >= a.min_area and m["solidity"] >= a.min_solidity
                and (m["border"] == 0 or not a.drop_border)
                and m["blur"] >= a.min_blur and m["glare"] <= a.max_glare)

    good_train = {k for k in train_keys if good(k)}
    print(f"\nData uji (tidak dibersihkan): {len(test_keys)} potongan")
    print("Data latih sebelum dan sesudah buang potongan buruk:")
    for c in CLASSES:
        n_all = sum(1 for k in train_keys if k[1] == c)
        n_ok = sum(1 for k in good_train if k[1] == c)
        print(f"  {c:>13}: {n_all:>6} -> {n_ok:>6}  (dibuang {n_all - n_ok}, {1 - n_ok / max(n_all, 1):.0%})")

    configs = [
        ("Dasar (jurnal apa adanya)", raw, "jurnal", False),
        ("+ buang potongan buruk", raw, "jurnal", True),
        ("+ abaikan kilap dan bayangan", raw, "jurnal_trim", False),
        ("+ white balance foto", wb, "jurnal", False),
        ("buang buruk + kilap/bayangan", raw, "jurnal_trim", True),
        ("buang buruk + white balance", wb, "jurnal", True),
        ("kilap/bayangan + white balance", wb, "jurnal_trim", False),
        ("semuanya", wb, "jurnal_trim", True),
    ]

    results = []
    print(f"\n{'konfigurasi':<34} {'akurasi':>14} {'rata2/kelas':>14}   recall mentah / cukup / matang   latih")
    for name, d, profile, clean in configs:
        tr_keys = good_train if clean else train_keys
        key_arr = list(zip(d["split"], d["cls"], d["file"]))
        tr_i = np.array([i for i, k in enumerate(key_arr) if k in tr_keys])
        te_i = np.array([i for i, k in enumerate(key_arr) if k in test_keys])
        X = d["X"][profile]
        y = d["cls"]
        accs, bals, recs = [], [], []
        n_fit = 0
        for seed in range(a.seeds):
            sel = tr_i[cap_indices(y[tr_i], a.max_per_class, seed)]
            n_fit = len(sel)
            model = fit_model(X[sel], y[sel], k=3, profile="jurnal")
            pred = model.pipeline.predict(X[te_i])
            accs.append(accuracy_score(y[te_i], pred))
            bals.append(balanced_accuracy_score(y[te_i], pred))
            cm = confusion_matrix(y[te_i], pred, labels=CLASSES)
            recs.append(cm.diagonal() / np.maximum(cm.sum(axis=1), 1))
        accs, bals, recs = np.array(accs), np.array(bals), np.array(recs).mean(axis=0)
        row = {"config": name, "profile": profile, "white_balance": d is wb, "clean_train": clean,
               "accuracy": float(accs.mean()), "accuracy_std": float(accs.std()),
               "balanced": float(bals.mean()), "balanced_std": float(bals.std()),
               "recall": dict(zip(CLASSES, map(float, recs))), "n_fit": int(n_fit), "n_test": int(len(te_i))}
        results.append(row)
        print(f"{name:<34} {accs.mean():>7.2%}±{accs.std():.2%} {bals.mean():>7.2%}±{bals.std():.2%}   "
              f"{recs[0]:>5.0%} / {recs[1]:>5.0%} / {recs[2]:>5.0%}   {n_fit}", flush=True)

    out = a.out or (a.data.parent / "jurnal_experiment.json")
    out.write_text(json.dumps({"thresholds": {"min_area": a.min_area, "min_solidity": a.min_solidity,
                                              "min_blur": a.min_blur, "max_glare": a.max_glare},
                               "seeds": a.seeds, "results": results}, indent=2), encoding="utf-8")
    print(f"\nHasil disimpan ke {out}")


if __name__ == "__main__":
    main()
