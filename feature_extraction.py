from collections import deque
from math import dist
from statistics import mean, median

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 308, 13, 14, 81, 178, 311, 402]
NORMAL_EAR = 0.285  # rata-rata EAR kelas Normal pada dataset


def eye_ratio(p, i):
    a, b, c, d, e, f = (p[k] for k in i)
    return (dist(b, f) + dist(c, e)) / (2 * dist(a, d))


def ear_mar(p):
    ear = (eye_ratio(p, RIGHT_EYE) + eye_ratio(p, LEFT_EYE)) / 2
    l, r, *v = (p[k] for k in MOUTH)
    mar = sum(dist(v[i], v[i + 1]) for i in (0, 2, 4)) / (3 * dist(l, r))
    return ear, mar


class FeatureTracker:
    WARMUP = 30  # detik sebelum frekuensi kedipan layak dipakai

    def __init__(self, threshold=0.21, calibrate=True):
        self.threshold, self.calibrate = threshold, calibrate
        self.scale, self.samples = 1.0, []
        self.reset()

    def reset(self):
        self.start = self.closed_since = None
        self.frames, self.blinks, self.closures = deque(), deque(), deque()

    def update(self, ear, mar, now):
        if self.start is None:
            self.start = now
        age = now - self.start
        # Kalibrasi: 5 detik pertama mata terbuka dan menatap kamera
        if self.calibrate and self.samples is not None:
            self.samples.append(ear)
            if age >= 5:
                self.scale = NORMAL_EAR / median(self.samples)
                self.samples = None
                self.reset()
            return None
        ear *= self.scale

        current = 0.0
        if ear < self.threshold:
            if self.closed_since is None:
                self.closed_since = now
            current = now - self.closed_since
        elif self.closed_since is not None:
            length = now - self.closed_since
            self.closures.append((now, length))
            if 0.05 <= length < 1.0:
                self.blinks.append(now)
            self.closed_since = None

        self.frames.append((now, ear, mar))
        while self.frames[0][0] < now - 3:       # rata-rata EAR/MAR: 3 detik
            self.frames.popleft()
        while self.closures and self.closures[0][0] < now - 10:  # 10 detik
            self.closures.popleft()
        while self.blinks and self.blinks[0] < now - 60:         # 60 detik
            self.blinks.popleft()

        return {
            "EAR_mean": mean(f[1] for f in self.frames),
            "MAR_mean": mean(f[2] for f in self.frames),
            "eye_closed_duration_sec": max([current] + [c[1] for c in self.closures]),
            "blink_rate_per_min": len(self.blinks) * 60 / max(min(age, 60), 1),
            "current_closure": current,
            "ready": age >= self.WARMUP,
        }
