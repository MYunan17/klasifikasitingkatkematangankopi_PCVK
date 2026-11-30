# Kopi Matang

Aplikasi web untuk mengklasifikasikan tingkat kematangan buah kopi (**mentah**, **cukup matang**, **matang**) dari sebuah foto. Pengguna mengunggah foto buah kopi, lalu aplikasi membaca warnanya dan menentukan kelasnya.

Metode mengikuti jurnal *Klasifikasi Tingkat Kematangan Buah Kopi Berdasarkan Deteksi Warna Menggunakan Metode KNN dan PCA* (Raysyah dkk., JSiI 2021): fitur warna RGB dan HSV, PCA, lalu K-Nearest Neighbor dengan K = 3. Backend ditulis dengan Python (FastAPI) dan sekaligus menyajikan halaman webnya, jadi cukup satu server.

## Fitur

- Unggah foto lewat seret-lepas atau pilih file, hasil muncul dalam sekejap.
- Hasil berupa kelas kematangan, keyakinan (suara tiga tetangga KNN), serta nilai RGB dan HSV rata-rata buah.
- Dua varian metode yang bisa dipilih dan dibandingkan: **Standar** dan **Jurnal** (meniru jurnal).
- Halaman **Riwayat** (disimpan di browser), **Dataset**, dan **Metode** (matriks kebingungan dan akurasi dibaca dari hasil pelatihan).
- Foto yang tidak mirip buah kopi di data latih ditolak sebagai "Tidak dikenali".
- Mode terang dan gelap mengikuti pengaturan sistem.

## Cara kerja

```
foto -> perkecil (sisi terpanjang 200 px) -> pisahkan buah dari latar -> ukur warna
     -> (StandardScaler) -> PCA -> KNN (K = 3) -> kelas + keyakinan
```

### Dua varian

| | Standar | Jurnal |
|---|---|---|
| Pemisahan buah | mask HSV (saturasi dan terang) | grayscale, ambang Otsu, morfologi |
| Fitur | 12: rata-rata dan simpangan baku R, G, B, S, V, ditambah sin dan cos hue | 7: rata-rata R, G, B, H, S, V, dan Area |
| Praproses fitur | StandardScaler | tanpa scaler (semua fitur di rentang 0-1) |
| PCA | 95% varians | 2 komponen |
| KNN | K = 3, Euclidean | K = 3, Euclidean |

Varian Standar memakai sin dan cos dari hue karena hue bersifat melingkar: merah berada di sekitar 0 dan 360 derajat, jadi rata-rata biasa akan memecahnya.

Varian Jurnal meniru Raysyah dkk. (2021). Jurnal tidak merinci statistik warna yang dipakai, jadi di sini dipakai rata-rata. Jurnal juga mengganti latar foto secara manual, sedangkan di sini foto dipakai apa adanya.

Jika jarak ke contoh latih terlalu jauh (di atas 1,5 kali persentil ke-99 jarak antar data latih), hasilnya `unknown` dan antarmuka menampilkan "Tidak dikenali".

## Instalasi

Butuh Python 3.10 atau lebih baru (diuji di 3.12).

```bash
git clone <url-repositori-ini>
cd kopi-matang

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux dan macOS

pip install -r requirements.txt
```

Berkas model (`model*.joblib`) tidak disertakan di repositori. Latih dulu modelnya lewat salah satu opsi di bawah.

## Melatih model

### Opsi A: coba cepat dengan data sintetis

Membuat gambar elips berwarna sebagai pengganti foto kopi, cukup untuk mencoba seluruh alur.

```bash
python tools/make_synthetic.py --out dataset --per-class 60
python train.py --profile both
python -m uvicorn app.main:app --reload
```

Buka http://127.0.0.1:8000. Akurasi dari data sintetis tidak mewakili foto kopi asli, dan halaman menampilkan peringatannya.

### Opsi B: dataset asli (ciencia-cafeto, Roboflow Universe)

1. Buka https://universe.roboflow.com/ciencia-cafeto/coffee-fruit-maturity-befkg
2. Pilih **Download Dataset**, format **YOLOv8** (atau YOLO11), unduh zip (perlu akun Roboflow gratis), lalu ekstrak ke folder `roboflow_export`.
3. Potong tiap buah dan petakan kelasnya (hapus folder `dataset` lama bila ada data sintetis):

```bash
python tools/prepare_dataset.py --src roboflow_export --out dataset
```

Pemetaan kelas: `unripe` menjadi mentah, `semi_ripe` menjadi cukup_matang, `ripe` menjadi matang. `overripe` dan `dry` dilewati, atau tambahkan `--overripe-as-matang`. Label dataset berupa poligon, jadi piksel di luar buah diganti abu-abu netral sebelum fitur diambil. Skrip juga menulis `dataset/meta.csv` (ukuran, kebulatan, ketajaman, dan kilap tiap buah). Pembagian train, valid, dan test bawaan dipertahankan.

4. Latih:

```bash
python train.py --profile both
```

`--profile` bisa `standar` (menghasilkan `model.joblib`), `jurnal` (`model_jurnal.joblib`), atau `both`, yang juga mencetak tabel perbandingan. Metrik tiap varian ditulis ke `metrics_standar.json` dan `metrics_jurnal.json`.

Catatan penting tentang pelatihan:

- Folder `train` berisi 3 versi hasil augmentasi tiap foto, jadi data uji diambil dari folder `valid` dan `test` supaya salinan foto yang sama tidak bocor ke pengujian. Tanpa subfolder itu, data dibagi acak 2/3 latih dan 1/3 uji.
- Dataset sangat timpang (mentah jauh lebih banyak dari dua kelas lain), jadi sampel latih dibatasi 1.500 per kelas (`--max-per-class`). Karena itu akurasi dilaporkan dua macam: akurasi biasa dan rata-rata per kelas.
- Setelah evaluasi, model akhir dilatih ulang dengan seluruh data.
- Windows membatasi path 260 karakter dan nama file Roboflow panjang. Taruh `roboflow_export` dan `dataset` di folder dengan path pendek bila perintah gagal membaca file.

## Menjalankan

```bash
python -m uvicorn app.main:app --port 8000
```

Lalu buka http://127.0.0.1:8000.

## Hasil

Dataset ciencia-cafeto (versi 2), setelah dipotong per buah: mentah 22.746, cukup matang 1.947, matang 3.240 potongan. Data uji (valid dan test) berjumlah 4.002 potongan.

| | Standar | Jurnal |
|---|---|---|
| Komponen PCA | 5 (96,0% varians) | 2 (73,9% varians) |
| Akurasi biasa | 93,20% | 83,61% |
| Akurasi rata-rata per kelas | 82,24% | 72,96% |
| Recall mentah | 97% | 87% |
| Recall cukup matang | 70% | 57% |
| Recall matang | 80% | 74% |

Kelas cukup matang paling sulit dan kesalahannya hampir semuanya tertukar dengan matang. Angka ini lebih rendah dari 97,77% di jurnal, yang diuji pada 45 gambar dengan latar yang diganti manual, jadi keduanya tidak bisa dibandingkan langsung.

### Percobaan pembersihan data untuk varian Jurnal

Metode jurnal dipertahankan persis (Otsu, RGB + HSV + Area, PCA 2 komponen, K = 3). Yang diubah hanya datanya, lalu semua kombinasi diuji pada data uji yang sama (4.004 potongan, tidak dibersihkan), rata-rata 5 acakan sampel latih.

```bash
python tools/prepare_dataset.py --src roboflow_export --out dataset
python tools/prepare_dataset.py --src roboflow_export --out dataset_wb --white-balance
python tools/jurnal_experiment.py --data dataset --data-wb dataset_wb
```

| Konfigurasi | Akurasi biasa | Rata-rata per kelas |
|---|---|---|
| Dasar (jurnal apa adanya) | 84,02% | 73,30% |
| + buang potongan buruk (latih saja) | 82,68% | 71,01% |
| + abaikan kilap dan bayangan | 82,68% | 71,67% |
| + white balance seluruh foto | 85,07% | 73,56% |
| buang buruk + white balance | 86,23% | 73,39% |
| semuanya | 86,07% | 71,88% |

"Potongan buruk" adalah buah dengan luas kurang dari 1.500 piksel, bentuk bolong (kebulatan di bawah 0,85, biasanya tertutup buah lain), buram (varians Laplacian di bawah 10), atau kilap lebih dari 15%. Cara ini membuang 19 sampai 24% data latih per kelas.

Kesimpulannya, pembersihan menaikkan akurasi biasa sampai sekitar 2 poin, tetapi hampir semuanya dari kelas mentah yang dominan. Akurasi rata-rata per kelas tidak naik, dan recall cukup matang tetap sekitar 50 sampai 59%. Membuang potongan buruk dari data latih saja malah menurunkan akurasi, karena data uji dan foto sungguhan tetap berisi potongan seperti itu. Hasil terbaik juga butuh white balance seluruh foto, yang bisa merusak warna pada foto satu buah, sehingga varian Jurnal di aplikasi tidak diubah. Batas utamanya ada di metode jurnal sendiri (PCA 2 komponen hanya menyimpan 73,9% varians). Selisih kecil antara tabel ini dan tabel hasil di atas berasal dari pengacakan sampel latih dan beberapa potongan yang gagal dibaca.

## Halaman web

Menu di sisi kiri membuka empat halaman (alamatnya `#pindai`, `#riwayat`, `#dataset`, `#metode`):

- **Pindai**: unggah foto, lalu pilih varian Standar atau Jurnal.
- **Riwayat**: semua hasil (maksimal 50) yang tersimpan di browser, dengan tombol hapus dua langkah. Fotonya tidak disimpan.
- **Dataset**: sumber, pemetaan kelas, jumlah potongan per kelas, dan pembagian train, valid, test.
- **Metode**: alur, perbandingan Standar dan Jurnal, matriks kebingungan, dan batasan. Angkanya dibaca dari `metrics_*.json` lewat `GET /api/info`.

Frontend memakai HTML, CSS, dan JavaScript biasa dalam satu file (`static/index.html`), tanpa framework dan tanpa langkah build.

## API

| Endpoint | Fungsi |
|---|---|
| `GET /api/health` | status model dan metadata (akurasi uji, K, komponen PCA) |
| `GET /api/info` | metrik pelatihan (matriks kebingungan, recall) |
| `POST /api/predict?mode=standar` | unggah gambar (`file`, maks 5 MB), `mode` = `standar` atau `jurnal`; balasan JSON berisi label, keyakinan, suara tetangga, RGB dan HSV rata-rata |

Contoh:

```bash
curl -F "file=@buah.jpg;type=image/jpeg" "http://127.0.0.1:8000/api/predict?mode=standar"
```

Kode galat: 400 bukan gambar valid atau mode belum dilatih, 413 terlalu besar, 415 bukan gambar, 422 buah tidak terdeteksi, 503 model belum dilatih.

## Tes

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Tes mencakup ekstraksi fitur, pelatihan pada data sintetis, endpoint API, dan penanganan masukan yang salah.

## Struktur proyek

```
app/
  main.py          rute API dan penyajian halaman web
  features.py      ekstraksi fitur warna (profil standar dan jurnal)
  model.py         StandardScaler, PCA, dan KNN
  detector.py      mode tandan (nonaktif, lihat bagian eksperimental)
static/
  index.html       antarmuka web
  samples/         foto contoh dari data uji
tools/
  prepare_dataset.py            potong buah dari ekspor Roboflow, tulis meta.csv
  make_synthetic.py             dataset sintetis untuk mencoba alur
  jurnal_experiment.py          percobaan pembersihan data varian Jurnal
  prepare_detector_dataset.py   dataset detektor (mode tandan)
  train_detector.py             pelatihan detektor (mode tandan)
tests/             tes otomatis
train.py           pelatihan dan evaluasi model
```

## Batasan

- Pencahayaan sangat memengaruhi warna. Foto di cahaya alami dengan buah memenuhi bingkai.
- Aplikasi ditujukan untuk foto satu buah yang jelas. Foto satu tandan dengan latar ramai membuat pemisahan buah dari latar tidak akurat, sehingga hasilnya bisa salah.
- Kelas cukup matang paling sulit dibedakan dari matang.
- Buah kering atau terlalu matang tetap diberi salah satu dari tiga label.
- Keyakinan adalah porsi suara tiga tetangga (33%, 67%, atau 100%), bukan probabilitas sebenarnya.

## Fitur eksperimental: mode tandan (nonaktif)

Mode ini mendeteksi tiap buah di foto yang berisi banyak buah dengan model YOLO segmentasi (satu kelas "buah"), lalu mengklasifikasikan tiap buah dengan KNN dan PCA yang sama. Kodenya masih ada tetapi **dinonaktifkan**: bagian antarmukanya diberi komentar HTML (cari tulisan `MODE TANDAN` di `static/index.html`) dan endpoint `POST /api/detect` mengembalikan 503.

Untuk mengaktifkan kembali:

1. Pasang paket tambahan (PyTorch dan Ultralytics). Contoh untuk GPU NVIDIA, sesuaikan versi CUDA dengan driver Anda:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-detector.txt
```

2. Siapkan dataset deteksi dan latih detektor (bobot awal `yolo11n-seg.pt` diunduh otomatis oleh Ultralytics):

```bash
python tools/prepare_detector_dataset.py --src roboflow_export --out detector
python tools/train_detector.py --data detector/data.yaml --epochs 40 --device 0
```

3. Hapus tanda komentar `MODE TANDAN` di `static/index.html`.
4. Jalankan server dengan saklar aktif:

```bash
KOPI_ENABLE_DETECTOR=1 python -m uvicorn app.main:app --port 8000        # Linux dan macOS
$env:KOPI_ENABLE_DETECTOR = "1"; python -m uvicorn app.main:app --port 8000   # Windows PowerShell
```

Hasil percobaan dengan dataset ciencia-cafeto (657 foto latih, 40 epoch, RTX 3050, sekitar 14 menit): pada 93 foto uji, presisi 0,92, recall 0,914, dan mAP50 kotak dan mask 0,957. Detektor menemukan semua jenis buah, termasuk overripe dan dry, sedangkan klasifikasinya hanya punya tiga kelas.

Ultralytics berlisensi AGPL-3.0, jadi perhatikan ketentuannya bila aplikasi ini dibagikan sebagai layanan.

## Kredit

- Metode: Raysyah, S., Arinal, V., dan Mulyana, D. I. (2021). *Klasifikasi Tingkat Kematangan Buah Kopi Berdasarkan Deteksi Warna Menggunakan Metode KNN dan PCA*. Jurnal Sistem Informasi (JSiI), 8(2), 88-95. DOI: [10.30656/jsii.v8i2.3638](https://doi.org/10.30656/jsii.v8i2.3638).
- Dataset: [Coffee Fruit Maturity](https://universe.roboflow.com/ciencia-cafeto/coffee-fruit-maturity-befkg) oleh ciencia-cafeto, Roboflow Universe, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Foto di `static/samples/` berasal dari dataset ini.
