from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp

MODEL = Path(__file__).resolve().parent / "face_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/latest/face_landmarker.task")


class FaceDetector:
    def __init__(self):
        if not MODEL.exists():  # diunduh sekali saja
            tmp = MODEL.with_suffix(".tmp")
            urlretrieve(URL, tmp)
            tmp.replace(MODEL)
        vision = mp.tasks.vision
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                # dibaca sebagai bytes agar aman untuk path Windows apa pun
                base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1))

    def detect(self, frame_bgr, timestamp_ms):
        """Mengembalikan daftar titik (x, y) dalam piksel, atau None."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        return [(p.x * w, p.y * h) for p in result.face_landmarks[0]]

    def close(self):
        self.landmarker.close()
