import threading

MESSAGES = {
    "Normal": ("success", "Kondisi terindikasi normal."),
    "Mulai Lelah": ("warning", "Peringatan: terdapat indikasi mulai lelah."),
    "Indikasi Kelelahan Tinggi": ("error", "Peringatan: terdapat indikasi kelelahan tinggi."),
}


def beep():
    """Bunyi peringatan (Windows). Di sistem lain hanya peringatan visual."""
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=winsound.Beep, args=(1500, 500), daemon=True).start()
