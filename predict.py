import joblib
import pandas as pd
from pathlib import Path

# Memuat model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "naive_bayes.pkl"

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
features = saved_model["features"]

print("=== DETEKSI KELELAHAN PENGEMUDI ===")

# Memasukkan nilai fitur
ear = float(input("Masukkan nilai EAR: "))
mar = float(input("Masukkan nilai MAR: "))
duration = float(input("Durasi mata tertutup (detik): "))
blink = float(input("Frekuensi kedipan per menit: "))

# Membuat data prediksi
data = pd.DataFrame(
    [[ear, mar, duration, blink]],
    columns=features
)

# Melakukan prediksi
result = model.predict(data)[0]

print("\nHasil Klasifikasi:", result)

if result == "Normal":
    print("Kondisi terindikasi normal.")
elif result == "Mulai Lelah":
    print("Peringatan: terdapat indikasi mulai lelah.")
else:
    print("Peringatan: terdapat indikasi kelelahan tinggi.")
