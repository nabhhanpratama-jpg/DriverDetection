# Deteksi Kelelahan Pengemudi

## Cara menjalankan (Python 3.11 disarankan)
1. `python -m venv venv` lalu `venv\Scripts\activate` (Linux/Mac: `source venv/bin/activate`)
2. `pip install -r requirements.txt`
3. `python train_model.py`
4. `streamlit run app.py`

Opsional, tanpa kamera: `python predict.py`.
Saat kamera pertama kali dinyalakan perlu internet untuk mengunduh model wajah MediaPipe.

## Cara kerja fitur
- EAR dan MAR: rata-rata 3 detik terakhir.
- Durasi mata tertutup: penutupan terlama dalam 10 detik terakhir.
- Kedipan per menit: dihitung dari maksimal 60 detik terakhir; klasifikasi mulai setelah 30 detik.
- Kalibrasi menyesuaikan EAR Anda dengan skala dataset.

## Batasan
Dataset sintetis, jadi hasil hanya untuk demonstrasi. Skala MAR kamera (bibir dalam) bisa
berbeda dari dataset. Kacamata, pencahayaan, dan posisi wajah memengaruhi hasil.
train_model.py ada di folder utama (bukan model/) agar kode asli tidak perlu diubah.
