# Folder Gambar Hasil Uji Google Colab

Letakkan hasil export / screenshot grafik dari Google Colab ke folder ini agar langsung tampil di halaman **Sampling & Hasil Colab** (`/hasil-uji`):

- `resnet50v2_curve.png` — Kurva Accuracy & Loss ResNet50V2 (`.png` / `.jpg` / `.webp`)
- `mobilenetv2_curve.png` — Kurva Accuracy & Loss MobileNetV2
- `resnet50v2_cm.png` — Confusion Matrix ResNet50V2
- `mobilenetv2_cm.png` — Confusion Matrix MobileNetV2
- `comparison_chart.png` — Grafik perbandingan metrik akhir (opsional)

Jika file gambar belum ada di sini, halaman **Sampling & Hasil Colab** otomatis merender grafik bergaya Matplotlib/Colab dari data JSON/CSV di folder `config/` (bila sudah diisi).
