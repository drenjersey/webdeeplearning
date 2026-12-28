# Folder Model Deep Learning (`.keras`)

Letakkan kedua file model hasil training Google Colab / Kaggle di folder ini dengan **nama persis**:

1. `ResNet50V2_Durian.keras`
2. `MobileNetV2_Durian.keras`

Contoh path lengkap pada Windows:
- `d:\webdeeplearning\models\ResNet50V2_Durian.keras`
- `d:\webdeeplearning\models\MobileNetV2_Durian.keras`

Setelah kedua file diletakkan:
1. Pastikan urutan label pada `config/class_indices.json` sesuai dengan `train_generator.class_indices` saat training.
2. Jalankan ulang `python app.py` agar kedua model dimuat satu kali saat startup.
3. Cek indikator status model pada bagian kanan atas website (harus berubah menjadi **2/2 Model Siap**).

Catatan: Aplikasi **tidak** menggunakan model dummy atau prediksi acak jika file `.keras` belum tersedia.
