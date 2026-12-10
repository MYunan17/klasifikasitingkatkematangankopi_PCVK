import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.features import ImageError, NoFruitError, decode_image, extract_features
from app.model import RipenessModel, model_filename
from tools.make_synthetic import generate, make_image
from train import train


def solid(bgr, size=120):
    img = np.full((size, size, 3), 220, np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 3, bgr, -1)
    return img


def test_hue_red_wraps_around():
    f = extract_features(solid((30, 30, 190)))   # merah (BGR)
    hue = f.mean_hsv[0]
    assert hue < 15 or hue > 345


def test_hue_green():
    f = extract_features(solid((60, 150, 80)))
    assert 80 < f.mean_hsv[0] < 140


def test_no_fruit_on_plain_background():
    with pytest.raises(NoFruitError):
        extract_features(np.full((100, 100, 3), 200, np.uint8))
    with pytest.raises(NoFruitError):
        extract_features(np.full((100, 100, 3), 200, np.uint8), "jurnal")


def test_invalid_image_bytes():
    with pytest.raises(ImageError):
        decode_image(b"bukan gambar")


def test_unknown_profile():
    with pytest.raises(ValueError):
        extract_features(solid((30, 30, 190)), "lain")


def test_journal_profile_features():
    f = extract_features(solid((30, 30, 190)), "jurnal")      # RGB, HSV, Area
    assert f.vector.shape == (7,)
    assert 0.2 < f.vector[-1] < 0.5                            # area lingkaran / gambar
    assert f.mean_rgb[0] > 150 and f.mean_rgb[2] < 80          # merah


def test_journal_trim_ignores_glare():
    img = solid((30, 30, 190))
    cv2.circle(img, (60, 60), 8, (255, 255, 255), -1)          # kilap putih di dalam buah
    plain = extract_features(img, "jurnal")
    trim = extract_features(img, "jurnal_trim")
    assert trim.vector.shape == plain.vector.shape == (7,)
    assert trim.vector[2] < plain.vector[2]                    # biru rata-rata: kilap putih tidak ikut dihitung
    assert trim.vector[4] > plain.vector[4]                    # saturasi rata-rata lebih tinggi tanpa kilap


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("kopi")
    generate(root / "dataset", per_class=45, seed=1)
    out_dir = root / "models"
    metrics = train(root / "dataset", out_dir, profiles=("standar", "jurnal"), k=3)
    return out_dir, metrics


def test_training_accuracy_on_synthetic(trained):
    _, metrics = trained
    assert metrics["standar"]["accuracy"] >= 0.85
    assert metrics["standar"]["n_components"] >= 1
    assert metrics["jurnal"]["n_components"] == 2
    assert metrics["jurnal"]["accuracy"] > 0.5                  # jauh di atas acak (0,33)


def _jpeg(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _load(out_dir, *profiles):
    return {p: RipenessModel.load(out_dir / model_filename(p)) for p in profiles}


def test_api_predicts_each_class(trained):
    out_dir, _ = trained
    rng = np.random.default_rng(99)
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        for cls in ("mentah", "cukup_matang", "matang"):
            r = client.post("/api/predict", files={"file": ("a.jpg", _jpeg(make_image(cls, rng)), "image/jpeg")})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["label"] == cls
            assert body["mode"] == "standar"
            assert sum(body["votes"].values()) == body["k"]
            assert len(body["features"]) == 12                   # fitur varian Standar
            assert set(body["histogram"]) == {"r", "g", "b", "h", "s", "v"}
            assert all(len(h) == body["bins"] for h in body["histogram"].values())
            assert all(abs(sum(h) - 1) < 0.02 for h in body["histogram"].values())


def test_api_mode_selection(trained):
    out_dir, _ = trained
    img = _jpeg(solid((30, 30, 190)))
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        r = client.post("/api/predict?mode=jurnal", files={"file": ("a.jpg", img, "image/jpeg")})
        assert r.status_code == 400 and "belum dilatih" in r.json()["detail"]
        client.app.state.models = _load(out_dir, "standar", "jurnal")
        r = client.post("/api/predict?mode=jurnal", files={"file": ("a.jpg", img, "image/jpeg")})
        assert r.status_code == 200, r.text
        assert r.json()["mode"] == "jurnal"
        assert list(r.json()["features"]) == ["r_mean", "g_mean", "b_mean", "h_mean", "s_mean", "v_mean", "area"]
        h = client.get("/api/health").json()
        assert set(h["models"]) == {"standar", "jurnal"}
        assert h["default_mode"] == "jurnal" and h["profile"] == "jurnal"
        # Tanpa parameter mode, varian Jurnal dipakai.
        r = client.post("/api/predict", files={"file": ("a.jpg", img, "image/jpeg")})
        assert r.status_code == 200 and r.json()["mode"] == "jurnal"


def test_default_mode_falls_back_when_jurnal_missing(trained):
    out_dir, _ = trained
    img = _jpeg(solid((30, 30, 190)))
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        assert client.get("/api/health").json()["default_mode"] == "standar"
        r = client.post("/api/predict", files={"file": ("a.jpg", img, "image/jpeg")})
        assert r.status_code == 200 and r.json()["mode"] == "standar"


def test_api_rejects_bad_input(trained):
    out_dir, _ = trained
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        assert client.post("/api/predict", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 415
        assert client.post("/api/predict", files={"file": ("a.jpg", b"x", "image/jpeg")}).status_code == 400
        blank = _jpeg(np.full((100, 100, 3), 200, np.uint8))
        assert client.post("/api/predict", files={"file": ("a.jpg", blank, "image/jpeg")}).status_code == 422


def _two_fruit_photo():
    """Foto buatan berisi dua buah berdampingan: matang di kiri, mentah di kanan."""
    rng = np.random.default_rng(5)
    left, right = make_image("matang", rng), make_image("mentah", rng)
    img = np.hstack([left, right])
    ring = cv2.ellipse2Poly((112, 112), (88, 92), 0, 0, 360, 15).astype(np.float32)
    return img, [ring, ring + np.array([224, 0], dtype=np.float32)]


def test_crop_instance_neutralizes_background():
    from app.detector import NEUTRAL, crop_instance
    img = np.full((200, 200, 3), (10, 20, 200), np.uint8)
    poly = cv2.ellipse2Poly((100, 100), (50, 50), 0, 0, 360, 10).astype(np.float32)
    crop = crop_instance(img, poly)
    assert crop is not None
    assert tuple(crop[0, 0]) == NEUTRAL                       # pojok di luar poligon
    h, w = crop.shape[:2]
    assert tuple(crop[h // 2, w // 2]) == (10, 20, 200)       # pusat tetap utuh
    assert crop_instance(img, np.array([[5, 5], [10, 5], [10, 10]], np.float32)) is None   # terlalu kecil


def test_classify_instances_per_fruit(trained):
    from app.detector import classify_instances, summarize
    out_dir, _ = trained
    model = _load(out_dir, "standar")["standar"]
    img, polys = _two_fruit_photo()
    fruits = classify_instances(img, [(polys[0], 0.9), (polys[1], 0.8)], model)
    assert [f["label"] for f in fruits] == ["matang", "mentah"]
    assert summarize(fruits) == {"mentah": 1, "cukup_matang": 0, "matang": 1, "tidak_dikenali": 0}
    assert all(0 <= v <= 1 for f in fruits for p in f["polygon"] for v in p)


class FakeDetector:
    def __init__(self, polys):
        self.polys = polys

    def detect(self, img):
        return [(p, 0.9 - 0.1 * i) for i, p in enumerate(self.polys)]


def test_api_detect_per_fruit(trained):
    out_dir, _ = trained
    img, polys = _two_fruit_photo()
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        client.app.state.detector = FakeDetector(polys)
        r = client.post("/api/detect", files={"file": ("a.jpg", _jpeg(img), "image/jpeg")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["total"] == 2
        assert body["summary"]["matang"] == 1 and body["summary"]["mentah"] == 1
        assert (body["width"], body["height"]) == (448, 224)
        assert client.get("/api/health").json()["detector"] is True


def test_api_detect_without_detector_or_fruit(trained):
    out_dir, _ = trained
    img, _ = _two_fruit_photo()
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        client.app.state.detector = None
        r = client.post("/api/detect", files={"file": ("a.jpg", _jpeg(img), "image/jpeg")})
        assert r.status_code == 503
        client.app.state.detector = FakeDetector([])
        r = client.post("/api/detect", files={"file": ("a.jpg", _jpeg(img), "image/jpeg")})
        assert r.status_code == 422


def test_api_info_reads_metrics(tmp_path, monkeypatch):
    (tmp_path / "metrics_standar.json").write_text('{"accuracy": 0.9, "confusion_matrix": [[1]]}')
    (tmp_path / "detector_metrics.json").write_text('{"epochs": 3}')
    monkeypatch.setattr(app_main, "MODEL_DIR", tmp_path)
    with TestClient(app_main.app) as client:
        body = client.get("/api/info").json()
        assert body["models"] == {"standar": {"accuracy": 0.9, "confusion_matrix": [[1]]}}
        assert body["detector"] is None                       # mode tandan nonaktif secara default
        client.app.state.detector = FakeDetector([])
        assert client.get("/api/info").json()["detector"] == {"epochs": 3}
    monkeypatch.setattr(app_main, "MODEL_DIR", tmp_path / "kosong")
    with TestClient(app_main.app) as client:
        assert client.get("/api/info").json() == {"models": {}, "detector": None}


def test_tandan_mode_off_by_default(trained, monkeypatch):
    monkeypatch.delenv("KOPI_ENABLE_DETECTOR", raising=False)
    out_dir, _ = trained
    img, _ = _two_fruit_photo()
    with TestClient(app_main.app) as client:
        client.app.state.models = _load(out_dir, "standar")
        assert client.get("/api/health").json()["detector"] is False
        r = client.post("/api/detect", files={"file": ("a.jpg", _jpeg(img), "image/jpeg")})
        assert r.status_code == 503 and "tidak aktif" in r.json()["detail"]


def test_static_page_is_not_cached():
    with TestClient(app_main.app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.headers["cache-control"] == "no-cache"
        assert "cache-control" not in client.get("/api/health").headers


def test_cors_allows_github_pages_origin():
    origin = "https://contoh.github.io"
    with TestClient(app_main.app) as client:
        r = client.get("/api/health", headers={"Origin": origin})
        assert r.headers.get("access-control-allow-origin") in ("*", origin)
        pre = client.options("/api/predict", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST"})
        assert pre.status_code == 200
        assert pre.headers.get("access-control-allow-origin") in ("*", origin)


def test_page_uses_relative_paths_and_config():
    with TestClient(app_main.app) as client:
        html = client.get("/").text
        assert '<script src="config.js"></script>' in html
        assert 'src="/samples/' not in html and "fetch('/api" not in html
        assert client.get("/config.js").status_code == 200


def test_api_without_model_returns_503():
    with TestClient(app_main.app) as client:
        client.app.state.models = {}
        assert client.get("/api/health").json()["model_loaded"] is False
        r = client.post("/api/predict", files={"file": ("a.jpg", b"x", "image/jpeg")})
        assert r.status_code == 503
