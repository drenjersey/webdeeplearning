# DURIAN VISION AI

**AI-Powered Durian Leaf Variety Classification & Model Comparison**

Implementasi web full-stack untuk penelitian UAS berjudul:

> *"Perbandingan Kinerja Model ResNet50V2 dan MobileNetV2 pada Klasifikasi Varietas Durian Berdasarkan Citra Daun Menggunakan Transfer Learning."*

Aplikasi web ini dibangun menggunakan **Python (Flask)**, **TensorFlow/Keras**, **NumPy**, **Pillow**, **Pandas**, **HTML5/CSS3**, **JavaScript**, dan **Chart.js** dengan desain *Dark AI Dashboard* responsif.

> **Penting:** Aplikasi ini **tidak** melakukan training ulang, **tidak** menggunakan model dummy/prediksi acak, dan **tidak** mengarang angka akurasi penelitian. Jika model `.keras` atau data evaluasi belum tersedia, antarmuka menampilkan status jujur (*Mode Menunggu Model* / *Data evaluasi belum diimpor*).

---

## Fitur Utama

1. **Dashboard Overview (`/`)** — Hero visual daun durian, ringkasan penelitian, jumlah kelas, status kedua model, dan akurasi testing aktual (bila sudah diimpor).
2. **Klasifikasi Ganda Real-Time (`/classification`)** — Area upload *drag-and-drop*, validasi JPG/JPEG/PNG/WEBP (maks. 10 MB), pemrosesan di memori (tidak disimpan permanen), animasi pemindaian, hasil prediksi berdampingan **ResNet50V2** & **MobileNetV2**, probabilitas keempat kelas, grafik Chart.js, serta analisis kesamaan & selisih confidence (dengan penegasan **Confidence ≠ Akurasi**).
3. **Public Testing – External Image Validation (`/public-testing`)** — Enam slot uji gambar baru eksternal (**Bawor ×2**, **DuriHitam ×1**, **MusangKing ×2**, **SuperTembaga ×1**), unggah satu per satu atau sekaligus, perbandingan label operator, grafik benar/salah, export CSV, dan peringatan tegas bahwa persentase ini adalah *hasil uji coba eksternal terbatas*, **bukan** akurasi testing resmi penelitian.
4. **Model Comparison (`/comparison`)** — Tabel & grafik perbandingan Accuracy, Precision, Recall, F1-Score, Training Time, Confusion Matrix kedua model, serta kurva Training/Validation Accuracy & Loss dari file JSON/CSV hasil Google Colab/Kaggle.
5. **Dataset (`/dataset`)** — Empat kartu varietas (`Bawor`, `DuriHitam`, `MusangKing`, `SuperTembaga`) dengan jumlah Training, Validation, Testing, Total aktual dari `config/dataset_metadata.json`, foto sampel opsional, dan tabel verifikasi `class_indices.json`.
6. **About Research (`/about`)** — Judul penelitian, parameter eksperimen (Transfer Learning, 224×224, Adam, LR `0.00005`, split `70/15/15`, ImageNet), alur inferensi, perbandingan arsitektur, dan batasan *closed-set*.

---

## Struktur Project

```text
webdeeplearning/
├── app.py                        # Server Flask, route halaman, REST API, startup load model
├── requirements.txt              # Daftar dependensi Python
├── README.md                     # Panduan instalasi & penggunaan lengkap
├── models/
│   ├── README.md                 # Panduan penempatan model .keras
│   ├── ResNet50V2_Durian.keras   # [MASUKKAN MODEL ANDA]
│   └── MobileNetV2_Durian.keras  # [MASUKKAN MODEL ANDA]
├── config/
│   ├── class_indices.json        # Pemetaan indeks kelas (verifikasi!)
│   ├── model_metrics.json        # Hasil evaluasi aktual (JSON)
│   ├── dataset_metadata.json     # Jumlah citra aktual per kelas & split
│   └── evaluation_data/          # Folder opsional CSV evaluasi Pandas
│       └── README.md
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py          # Validasi file, resize 224x224 RGB, preprocess_input terpisah
│   ├── prediction.py             # Singleton ModelManager (load 1x saat startup) & inferensi
│   └── evaluation.py             # Pembaca JSON/CSV (Pandas) & metadata dataset
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── classification.html
│   ├── public_testing.html
│   ├── comparison.html
│   ├── dataset.html
│   └── about.html
└── static/
    ├── css/style.css
    ├── js/
    │   ├── main.js
    │   ├── classification.js
    │   ├── public_testing.js
    │   └── comparison.js
    └── images/
        ├── hero-durian-leaf.jpg
        └── samples/              # Opsional: Bawor.jpg, DuriHitam.jpg, MusangKing.jpg, SuperTembaga.jpg
```

---

## Panduan Instalasi & Menjalankan di Windows (VS Code)

### 1. Membuka Folder Project melalui VS Code
1. Buka **Visual Studio Code**.
2. Klik **File → Open Folder...** lalu pilih folder project (`d:\webdeeplearning`).
3. Buka terminal terintegrasi di VS Code: **Terminal → New Terminal** (pastikan menggunakan PowerShell).

### 2. Membuat Virtual Environment
> **Catatan kompatibilitas Python & TensorFlow di Windows:**
> TensorFlow paling stabil berjalan pada **Python 3.10 – 3.12**. Jika komputer Anda memiliki Python 3.10 dan 3.13 sekaligus (seperti `C:\Users\<user>\AppData\Local\Programs\Python\Python310\python.exe`), disarankan memakai Python 3.10/3.11/3.12 untuk environment TensorFlow:

```powershell
# Jika Python default sudah 3.10 - 3.12:
python -m venv venv

# ATAU gunakan Python 3.10 secara eksplisit (direkomendasikan jika default Python 3.13):
py -3.10 -m venv venv
```

### 3. Mengaktifkan Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```
Jika muncul error kebijakan eksekusi PowerShell (`running scripts is disabled`), jalankan perintah ini satu kali di terminal saat ini lalu ulangi aktivasi:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\venv\Scripts\Activate.ps1
```
Jika menggunakan **Command Prompt (`cmd`)**:
```cmd
venv\Scripts\activate.bat
```

### 4. Menginstal Requirements
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Menempatkan Dua Model `.keras`
Salin kedua file hasil training Google Colab/Kaggle ke folder `models/` dengan nama persis:
- `models\ResNet50V2_Durian.keras`
- `models\MobileNetV2_Durian.keras`

### 6. Memeriksa Konfigurasi Nama Kelas (`class_indices.json`)
Buka `config/class_indices.json`. Pastikan urutan indeks sama persis dengan output `train_generator.class_indices` saat training:
```json
{
  "classes": {
    "Bawor": 0,
    "DuriHitam": 1,
    "MusangKing": 2,
    "SuperTembaga": 3
  },
  "verified": true
}
```
> Anda juga boleh mengganti isi file langsung dengan `class_indices.json` asli dari Google Colab (format `{"Bawor": 0, ...}` atau `{"0": "Bawor", ...}`), karena sistem otomatis mendukung ketiga format tersebut.

### 7. Menjalankan Flask
```powershell
python app.py
```
Saat pertama kali dijalankan, kedua model `.keras` akan dimuat **satu kali** saat startup. (`use_reloader=False` sudah diaktifkan agar model tidak dimuat dua kali.)

### 8. Membuka Website melalui Browser
Buka browser dan kunjungi alamat yang tercetak di terminal (default `5050` — atau otomatis memilih port yang tersedia seperti `8000`/`8080` jika diblokir Windows):
```text
http://127.0.0.1:5050
```

---

## Cara Mengimpor Data Evaluasi & Dataset Aktual dari Google Colab

### A. Mengisi `config/model_metrics.json` atau CSV di `config/evaluation_data/`
Di Google Colab, setelah evaluasi model, Anda bisa mengekspor data history langsung:
```python
import pandas as pd

# Ekspor kurva training/validation
pd.DataFrame(history_resnet.history).to_csv("resnet50v2_history.csv", index=False)
pd.DataFrame(history_mobilenet.history).to_csv("mobilenetv2_history.csv", index=False)

# Ekspor confusion matrix
pd.DataFrame(cm_resnet, index=class_names, columns=class_names).to_csv("confusion_matrix_resnet50v2.csv")
pd.DataFrame(cm_mobilenet, index=class_names, columns=class_names).to_csv("confusion_matrix_mobilenetv2.csv")
```
Letakkan keempat file CSV tersebut + `evaluation_summary.csv` (kolom: `model,accuracy,precision,recall,f1_score,training_time`) ke dalam folder `config/evaluation_data/`, lalu klik tombol **Muat Ulang Data Evaluasi** di halaman **Model Comparison**.

### B. Mengisi `config/dataset_metadata.json`
Ubah nilai `null` pada `train`, `validation`, `test`, dan `total` untuk masing-masing varietas (`Bawor`, `DuriHitam`, `MusangKing`, `SuperTembaga`) sesuai jumlah citra sebenarnya di dataset Anda.

### C. Menambahkan Foto Sampel Varietas (Opsional)
Taruh gambar contoh daun di `static/images/samples/`:
- `Bawor.jpg`
- `DuriHitam.jpg`
- `MusangKing.jpg`
- `SuperTembaga.jpg`

---

## Keamanan & Batasan Ilmiah

- Hanya menerima ekstensi **JPG, JPEG, PNG, WEBP** dan memverifikasi header citra dengan Pillow.
- Batas ukuran upload **10 MB**.
- Nama file disanitasi dengan `werkzeug.utils.secure_filename`.
- Gambar pengguna diproses sepenuhnya di memori (`io.BytesIO`) dan **tidak disimpan permanen** ke server.
- **Closed-set warning:** Model hanya dilatih untuk empat varietas durian (`Bawor`, `DuriHitam`, `MusangKing`, `SuperTembaga`). Citra dari luar dataset atau bukan daun durian dapat menghasilkan prediksi yang salah meski confidence tinggi.
- **Confidence ≠ Akurasi:** Nilai confidence menunjukkan probabilitas softmax untuk satu citra input, bukan akurasi pengujian keseluruhan penelitian.
