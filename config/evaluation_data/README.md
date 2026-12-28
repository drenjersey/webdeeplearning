# Folder Data Evaluasi Opsional (`CSV` / `JSON`)

Anda dapat mengimpor hasil evaluasi aktual dari Google Colab / Kaggle melalui salah satu dari dua cara:

## Cara 1 — Langsung ke `config/model_metrics.json`
Edit file `../model_metrics.json` dengan angka aktual (skala `0-1` atau `0-100`).

## Cara 2 — Taruh File CSV di Folder Ini
Sistem `utils/evaluation.py` membaca otomatis file berikut menggunakan **Pandas**:

1. `evaluation_summary.csv`
   Kolom yang didukung:
   `model,accuracy,precision,recall,f1_score,training_time`
   Contoh isi:
   ```csv
   model,accuracy,precision,recall,f1_score,training_time
   ResNet50V2,0.9450,0.9462,0.9450,0.9453,18m 42s
   MobileNetV2,0.9125,0.9140,0.9125,0.9128,11m 15s
   ```

2. `resnet50v2_history.csv` & `mobilenetv2_history.csv`
   File CSV langsung dari `pd.DataFrame(history.history).to_csv(...)`.
   Kolom yang didukung:
   `epoch,accuracy,val_accuracy,loss,val_loss` (kolom `epoch` opsional, akan otomatis bernomor 1..N).

3. `confusion_matrix_resnet50v2.csv` & `confusion_matrix_mobilenetv2.csv`
   Matriks 4×4 (boleh dengan header nama kelas & kolom index, atau matriks angka murni 4×4).

Setelah menaruh file CSV, klik tombol **Muat Ulang Data Evaluasi** di halaman *Model Comparison* atau refresh halaman.
