import time
from pathlib import Path

import cv2
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB

from utils import history
from utils.alert import MESSAGES, beep
from utils.preprocessing import to_model_input

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "naive_bayes.pkl"

st.set_page_config(page_title="Deteksi Kelelahan Pengemudi", layout="wide")
st.title("Sistem Deteksi Kelelahan Pengemudi")
st.caption("Prototipe akademik, bukan diagnosis medis atau alat keselamatan. "
           "Jangan diuji sambil berkendara.")

if not MODEL_PATH.exists():
    st.error("Model belum ada. Jalankan dulu: python train_model.py")
    st.stop()
saved = joblib.load(MODEL_PATH)
model, features = saved["model"], saved["features"]

page = st.sidebar.radio("Menu", ["Pemantauan Kamera", "Prediksi Manual",
                                 "Riwayat Deteksi", "Evaluasi Model"])


def show_result(box, label):
    kind, text = MESSAGES[label]
    getattr(box, kind)(f"**{label}**: {text}")


def monitor():
    from camera.camera import open_camera
    from detection.face_detection import FaceDetector
    from detection.feature_extraction import LEFT_EYE, MOUTH, RIGHT_EYE, FeatureTracker, ear_mar

    index = st.sidebar.number_input("Nomor kamera", 0, 5, 0)
    threshold = st.sidebar.slider("Ambang EAR mata tertutup", 0.10, 0.30, 0.21, 0.01)
    calibrate = st.sidebar.checkbox("Kalibrasi EAR (5 detik awal)", True)
    sound = st.sidebar.checkbox("Bunyi peringatan", True)
    save = st.sidebar.checkbox("Simpan riwayat", True)
    agree = st.checkbox("Saya setuju wajah saya diproses (video tidak disimpan).")
    if not st.toggle("Nyalakan kamera", disabled=not agree):
        return

    left, right = st.columns([3, 2])
    video, status, info = left.empty(), right.empty(), right.empty()
    detector, cap = FaceDetector(), open_camera(index)
    tracker = FeatureTracker(threshold, calibrate)
    last_save = last_beep = 0.0
    last_label, last_face = None, time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                status.error("Kamera tidak dapat dibaca.")
                break
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            points = detector.detect(frame, int(now * 1000))
            if points is None:
                if now - last_face > 2:
                    tracker.reset()
                status.info("Wajah tidak terdeteksi.")
                info.empty()
            else:
                last_face = now
                for i in RIGHT_EYE + LEFT_EYE + MOUTH:
                    cv2.circle(frame, tuple(map(int, points[i])), 2, (0, 255, 0), -1)
                v = tracker.update(*ear_mar(points), now)
                if v is None:
                    status.info("Kalibrasi: buka mata dan tatap kamera...")
                else:
                    label = None
                    if v["ready"]:
                        label = model.predict(to_model_input(v, features))[0]
                        show_result(status, label)
                    else:
                        status.info("Mengumpulkan data (30 detik)...")
                    long_closed = v["current_closure"] >= 1.5
                    if long_closed:
                        status.error("Peringatan: mata tertutup lama!")
                    risky = long_closed or label not in (None, "Normal")
                    if sound and risky and now - last_beep > 3:
                        beep()
                        last_beep = now
                    if save and label and (label != last_label or now - last_save >= 5):
                        history.save(v, label)
                        last_save, last_label = now, label
                    info.table(pd.DataFrame({
                        "Indikator": ["EAR", "MAR", "Durasi mata tertutup (dtk)", "Kedipan/menit"],
                        "Nilai": [f"{v[f]:.3f}" for f in features]}))
            video.image(frame, channels="BGR")
    finally:
        cap.release()
        detector.close()


if page == "Pemantauan Kamera":
    monitor()
elif page == "Prediksi Manual":
    fields = [("Nilai EAR", 0.28), ("Nilai MAR", 0.20),
              ("Durasi mata tertutup (detik)", 0.2), ("Kedipan per menit", 17.0)]
    values = {f: st.number_input(n, 0.0, value=d, format="%.3f")
              for f, (n, d) in zip(features, fields)}
    if st.button("Prediksi"):
        data = to_model_input(values, features)
        show_result(st, model.predict(data)[0])
        st.bar_chart(pd.Series(model.predict_proba(data)[0], index=model.classes_))
elif page == "Riwayat Deteksi":
    df = history.load()
    if df.empty:
        st.info("Belum ada riwayat.")
    else:
        st.dataframe(df, hide_index=True)
        st.download_button("Unduh CSV", df.to_csv(index=False), "riwayat.csv")
        if st.checkbox("Konfirmasi hapus") and st.button("Hapus riwayat"):
            history.clear()
            st.rerun()
else:
    data = pd.read_csv(BASE / "dataset" / "dataset_demo_kelelahan_pengemudi.csv")
    X, y = data[features], data["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pred = GaussianNB().fit(Xtr, ytr).predict(Xte)
    cv = cross_val_score(GaussianNB(), X, y,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
    st.warning("Dataset bersifat sintetis: angka ini tidak menunjukkan akurasi di dunia nyata.")
    a, b = st.columns(2)
    a.metric("Akurasi data uji", f"{accuracy_score(yte, pred):.1%}")
    b.metric("Akurasi 5-fold", f"{cv.mean():.1%}")
    st.subheader("Precision, recall, F1-score")
    st.dataframe(pd.DataFrame(classification_report(
        yte, pred, output_dict=True, zero_division=0)).T.round(2))
    st.subheader("Confusion matrix (baris: asli, kolom: prediksi)")
    labels = list(model.classes_)
    st.dataframe(pd.DataFrame(confusion_matrix(yte, pred, labels=labels), labels, labels))
