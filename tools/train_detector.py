"""Latih detektor buah (YOLO segmentasi, satu kelas) lalu salin bobot terbaik ke detector.pt.

Butuh paket tambahan: pip install -r requirements-detector.txt (PyTorch dan Ultralytics).
Bobot awal (yolo11n-seg.pt) diunduh otomatis oleh Ultralytics saat pertama kali dijalankan.

    python tools/train_detector.py --data C:\\kopi-data\\detector\\data.yaml --epochs 40
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="data.yaml hasil prepare_detector_dataset.py")
    ap.add_argument("--model", default="yolo11n-seg.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None, help="0 untuk GPU pertama, cpu untuk CPU (default: otomatis)")
    ap.add_argument("--runs", type=Path, default=BASE_DIR / "runs")
    ap.add_argument("--out", type=Path, default=BASE_DIR / "detector.pt")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.model)
    model.train(
        data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
        device=a.device, project=str(a.runs), name="detector", exist_ok=True,
        patience=10, plots=False,
    )
    best = Path(model.trainer.best)
    shutil.copy2(best, a.out)
    metrics = model.val(data=str(a.data), split="test", plots=False, verbose=False)
    import yaml

    root = Path(yaml.safe_load(a.data.read_text(encoding="utf-8"))["path"])
    images = {s: len(list((root / s / "images").glob("*"))) for s in ("train", "valid", "test")
              if (root / s / "images").is_dir()}
    info = {
        "model": a.model, "epochs": a.epochs, "imgsz": a.imgsz, "images": images,
        "test": {
            "precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
            "map50_box": round(float(metrics.box.map50), 3), "map50_mask": round(float(metrics.seg.map50), 3),
        },
    }
    (a.out.parent / "detector_metrics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Bobot terbaik disalin ke {a.out}")
    print(f"Uji (test): box mAP50 {metrics.box.map50:.3f}, mask mAP50 {metrics.seg.map50:.3f}")


if __name__ == "__main__":
    main()
