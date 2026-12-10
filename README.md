# Kopi Matang

Aplikasi web untuk mengklasifikasikan tingkat kematangan buah kopi (**mentah**, **cukup matang**, **matang**) dari sebuah foto. Pengguna mengunggah foto buah kopi, lalu aplikasi membaca warnanya dan menentukan kelasnya.

Metode mengikuti jurnal *Klasifikasi Tingkat Kematangan Buah Kopi Berdasarkan Deteksi Warna Menggunakan Metode KNN dan PCA* (Raysyah dkk., JSiI 2021): fitur warna RGB dan HSV, PCA, lalu K-Nearest Neighbor dengan K = 3. Backend ditulis dengan Python (FastAPI) dan sekaligus menyajikan halaman webnya, jadi cukup satu server.

## Fitur

- Unggah foto lewat seret-lepas atau pilih file, hasil muncul dalam sekejap.
- Hasil berupa kelas kematangan, keyakinan (suara tiga tetangga KNN), serta nilai RGB dan HSV rata-rata buah.
- Visualisasi ekstraksi fitur: grafik sebaran nilai piksel buah untuk kanal R, G, B, H, S, dan V (sumbu dalam persen rentang tiap kanal, tiap kurva bisa disembunyikan), grafik kedua khusus R, G, B pada intensitas 0-255 dengan garis rata-rata, serta daftar fitur yang dimasukkan ke model.
- Dua varian metode yang bisa dipilih dan dibandingkan: **Jurnal** (meniru jurnal, varian default) dan **Standar**.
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

Varian **Jurnal** adalah default aplikasi: halaman web membukanya lebih dulu dan API memakainya bila `mode` tidak disebut. Varian Standar bisa dipilih untuk perbandingan.

Varian Standar memakai sin dan cos dari hue karena hue bersifat melingkar: merah berada di sekitar 0 dan 360 derajat, jadi rata-rata biasa akan memecahnya.

Varian Jurnal meniru Raysyah dkk. (2021). Jurnal tidak merinci statistik warna yang dipakai, jadi di sini dipakai rata-rata. Jurnal juga mengganti latar foto secara manual, sedangkan di sini foto dipakai apa adanya.

Jika jarak ke contoh latih terlalu jauh (di atas 1,5 kali persentil ke-99 jarak antar data latih), hasilnya `unknown` dan antarmuka menampilkan "Tidak dikenali".

## Instalasi

Butuh Python 3.11 atau lebih baru (diuji di 3.12).

```bash
git clone <url-repositori-ini>
cd kopi-matang

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux dan macOS

pip install -r requirements.txt
```

Versi `scikit-learn` dipatok di `requirements.txt` karena berkas model (`.joblib`) terikat pada versi yang dipakai saat melatih.

## Menjalankan

Model hasil latih sudah disertakan di repositori (`model.joblib` untuk varian Standar dan `model_jurnal.joblib` untuk varian Jurnal, beserta `metrics_*.json`), jadi setelah instalasi aplikasi bisa langsung dijalankan tanpa dataset:

```bash
python -m uvicorn app.main:app --port 8000
```

Lalu buka http://127.0.0.1:8000. Dataset gambarnya tidak disertakan karena ukurannya besar. Bagian di bawah hanya perlu dibaca kalau Anda ingin melatih ulang.

## Menerbitkan ke web (GitHub Pages dan Render)

GitHub Pages hanya menyajikan berkas statis dan tidak bisa menjalankan Python, jadi aplikasi dipecah dua: halaman web (folder `static/`) di GitHub Pages, dan server Python di Render.

```
browser -> GitHub Pages   : index.html, config.js, samples/
        -> server Render  : /api/health, /api/predict, /api/info
```

1. **Server di Render**
   - Masuk ke https://render.com dengan akun GitHub.
   - Pilih **New > Blueprint**, lalu pilih repositori ini. Render membaca `render.yaml` dan membangun `Dockerfile` dengan paket gratis.
   - Setelah selesai, catat alamat servernya (misalnya `https://kopi-matang-api.onrender.com`) dan buka `/api/health` di alamat itu untuk memastikan server hidup.
2. **Halaman di GitHub Pages**
   - Di repositori: **Settings > Pages > Build and deployment > Source**, pilih **GitHub Actions**.
   - **Settings > Secrets and variables > Actions > Variables > New repository variable**: nama `KOPI_API_URL`, nilai alamat server dari langkah 1 (tanpa garis miring di akhir).
   - Push ke `main`, atau jalankan workflow **Deploy halaman ke GitHub Pages** dari tab **Actions**. Workflow `.github/workflows/pages.yml` menyalin `static/` dan menulis `config.js` berisi alamat server.
   - Halaman tersedia di `https://<username>.github.io/<nama-repositori>/`.
3. **Opsional:** batasi asal yang boleh memanggil API dengan mengisi `KOPI_CORS_ORIGINS` di **Environment** Render, misalnya `https://<username>.github.io`. Bila kosong, semua asal diizinkan.

Catatan:

- Paket gratis Render menidurkan server setelah lama tidak dipakai, sehingga akses pertama bisa butuh sekitar satu menit. Halaman menampilkan pesan selama menunggu. Ketentuan paket bisa berubah, jadi cek di situs Render.
- Foto yang diunggah dikirim ke server untuk diproses dan tidak disimpan.
- `Dockerfile` juga bisa dipakai di layanan lain yang mendukung Docker.
- Untuk pemakaian lokal tidak ada yang berubah: `config.js` di repositori berisi alamat kosong, sehingga halaman memanggil server yang menyajikannya.

## Melatih ulang model (opsional)

Melatih ulang menimpa `model*.joblib` yang disertakan. Untuk mencoba tanpa menimpanya, simpan ke folder lain dengan `--out-dir` dan beri tahu server lewat `KOPI_MODEL_DIR`.

### Opsi A: coba cepat dengan data sintetis

Membuat gambar elips berwarna sebagai pengganti foto kopi, cukup untuk mencoba seluruh alur.

```bash
python tools/make_synthetic.py --out dataset --per-class 60
python train.py --profile both --out-dir model_sintetis
```

```bash
KOPI_MODEL_DIR=model_sintetis python -m uvicorn app.main:app --port 8000          # Linux dan macOS
$env:KOPI_MODEL_DIR = "model_sintetis"; python -m uvicorn app.main:app --port 8000   # Windows PowerShell
```

Akurasi dari data sintetis tidak mewakili foto kopi asli, dan halaman menampilkan peringatannya.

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

`--profile` bisa `both` (default: kedua varian sekaligus, dengan tabel perbandingan), `jurnal` (`model_jurnal.joblib`), atau `standar` (`model.joblib`). Metrik tiap varian ditulis ke `metrics_standar.json` dan `metrics_jurnal.json`.

Catatan penting tentang pelatihan:

- Folder `train` berisi 3 versi hasil augmentasi tiap foto, jadi data uji diambil dari folder `valid` dan `test` supaya salinan foto yang sama tidak bocor ke pengujian. Tanpa subfolder itu, data dibagi acak 2/3 latih dan 1/3 uji.
- Dataset sangat timpang (mentah jauh lebih banyak dari dua kelas lain), jadi sampel latih dibatasi 1.500 per kelas (`--max-per-class`). Karena itu akurasi dilaporkan dua macam: akurasi biasa dan rata-rata per kelas.
- Setelah evaluasi, model akhir dilatih ulang dengan seluruh data.
- Windows membatasi path 260 karakter dan nama file Roboflow panjang. Taruh `roboflow_export` dan `dataset` di folder dengan path pendek bila perintah gagal membaca file.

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

- **Pindai**: unggah foto; varian Jurnal terpilih sejak awal dan bisa diganti ke Standar.
- **Riwayat**: semua hasil (maksimal 50) yang tersimpan di browser, dengan tombol hapus dua langkah. Fotonya tidak disimpan.
- **Dataset**: sumber, pemetaan kelas, jumlah potongan per kelas, dan pembagian train, valid, test.
- **Metode**: alur, perbandingan Standar dan Jurnal, matriks kebingungan, dan batasan. Angkanya dibaca dari `metrics_*.json` lewat `GET /api/info`.

Frontend memakai HTML, CSS, dan JavaScript biasa dalam satu file (`static/index.html`), tanpa framework dan tanpa langkah build.

## API

| Endpoint | Fungsi |
|---|---|
| `GET /api/health` | status model, `default_mode` (varian default), dan metadata tiap varian (akurasi uji, K, komponen PCA) |
| `GET /api/info` | metrik pelatihan (matriks kebingungan, recall) |
| `POST /api/predict?mode=jurnal` | unggah gambar (`file`, maks 5 MB), `mode` = `jurnal` (default bila tidak disebut) atau `standar`; balasan JSON berisi label, keyakinan, suara tetangga, RGB dan HSV rata-rata, `features` (fitur yang masuk ke model), dan `histogram` (sebaran nilai R, G, B, H, S, V dalam `bins` tiang, rentang tiap kanal dinormalkan ke 0-1) |

Contoh:

```bash
curl -F "file=@buah.jpg;type=image/jpeg" "http://127.0.0.1:8000/api/predict"               # varian Jurnal (default)
curl -F "file=@buah.jpg;type=image/jpeg" "http://127.0.0.1:8000/api/predict?mode=standar"  # varian Standar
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
static/
  index.html       antarmuka web
  samples/         foto contoh dari data uji
tools/
  prepare_dataset.py            potong buah dari ekspor Roboflow, tulis meta.csv
  make_synthetic.py             dataset sintetis untuk mencoba alur
  jurnal_experiment.py          percobaan pembersihan data varian Jurnal
tests/             tes otomatis
train.py           pelatihan dan evaluasi model
Dockerfile         image server API (dipakai Render)
render.yaml        blueprint Render
.github/workflows/pages.yml   terbitkan static/ ke GitHub Pages
```

`static/config.js` berisi alamat server yang dipanggil halaman web (kosong untuk pemakaian lokal).

## Batasan

- Pencahayaan sangat memengaruhi warna. Foto di cahaya alami dengan buah memenuhi bingkai.
- Aplikasi ditujukan untuk foto satu buah yang jelas. Foto dengan banyak buah dan latar ramai membuat pemisahan buah dari latar tidak akurat, sehingga hasilnya bisa salah.
- Kelas cukup matang paling sulit dibedakan dari matang.
- Buah kering atau terlalu matang tetap diberi salah satu dari tiga label.
- Keyakinan adalah porsi suara tiga tetangga (33%, 67%, atau 100%), bukan probabilitas sebenarnya.

## Kredit

- Metode: Raysyah, S., Arinal, V., dan Mulyana, D. I. (2021). *Klasifikasi Tingkat Kematangan Buah Kopi Berdasarkan Deteksi Warna Menggunakan Metode KNN dan PCA*. Jurnal Sistem Informasi (JSiI), 8(2), 88-95. DOI: [10.30656/jsii.v8i2.3638](https://doi.org/10.30656/jsii.v8i2.3638).
- Dataset: [Coffee Fruit Maturity](https://universe.roboflow.com/ciencia-cafeto/coffee-fruit-maturity-befkg) oleh ciencia-cafeto, Roboflow Universe, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Foto di `static/samples/` berasal dari dataset ini.
