import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Lokasi file
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "dataset_demo_kelelahan_pengemudi.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "naive_bayes.pkl"

# Membaca dataset
data = pd.read_csv(DATASET_PATH)

# Menentukan fitur dan label
features = [
    "EAR_mean",
    "MAR_mean",
    "eye_closed_duration_sec",
    "blink_rate_per_min"
]

X = data[features]
y = data["label"]

# Membagi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Membuat dan melatih model
model = GaussianNB()
model.fit(X_train, y_train)

# Menguji model
predictions = model.predict(X_test)

print("=== HASIL PELATIHAN MODEL ===")
print("Jumlah data:", len(data))
print("Data latih:", len(X_train))
print("Data uji:", len(X_test))
print("Akurasi:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nLaporan Klasifikasi:")
print(classification_report(y_test, predictions, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Menyimpan model
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "model": model,
    "features": features
}, MODEL_PATH)

print("\nModel berhasil disimpan:", MODEL_PATH)
