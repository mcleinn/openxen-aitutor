#!/usr/bin/env python
"""Measure audio/video offset of a test recording (logs/ws_test.mp4 + .wav from scripts/ws_test.py).

  lipsync_check.py video.mp4 audio.wav        (run with workers/landmarks/.venv/bin/python)

Compares how much the mouth region changes from frame to frame with how loud the speech is, and prints
the lag (frames of 40 ms) where the two match best. Positive = the mouth moves AFTER the sound (video
late), negative = before. Landmarks are only used to find the mouth; they are too coarse (whole pixels)
to measure mouth opening directly. Resolution is about one frame.
"""
import sys, wave
import cv2, numpy as np, face_alignment

video, wav = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(video)
frames = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    frames.append(fr)
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=False)
pts = np.concatenate([fa.get_landmarks(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB))[0][48:68]
                      for i in range(0, len(frames), max(1, len(frames) // 12))])
cx, cy = pts.mean(0)
w, h = np.ptp(pts[:, 0]) * 0.8, np.ptp(pts[:, 1]) * 1.2
x0, x1, y0, y1 = int(cx - w), int(cx + w), int(cy - h), int(cy + h * 1.3)
gray = [cv2.GaussianBlur(cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32) for f in frames]
# global (head) motion is removed by comparing against the motion of a same-size patch on the forehead
fy0 = max(0, y0 - int((y1 - y0) * 2.2))
ref = [cv2.GaussianBlur(cv2.cvtColor(f[fy0:fy0 + (y1 - y0), x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32) for f in frames]
move = np.array([0.0] + [np.abs(gray[i] - gray[i - 1]).mean() - np.abs(ref[i] - ref[i - 1]).mean() for i in range(1, len(gray))])
with wave.open(wav) as wv:
    sr = wv.getframerate()
    a = np.frombuffer(wv.readframes(wv.getnframes()), dtype=np.int16).astype(np.float32) / 32768
spf = sr // 25
n = min(len(move), len(a) // spf)
loud = np.log1p(np.array([np.sqrt(np.mean(a[i * spf:(i + 1) * spf] ** 2)) for i in range(n)]) * 50)
k = np.ones(3) / 3
m, l = np.convolve(move[:n], k, "same"), np.convolve(loud, k, "same")
z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
out = []
for lag in range(-12, 13):                 # mouth motion at t compared with loudness at t - lag
    x, y = (m[lag:], l[:n - lag]) if lag >= 0 else (m[:n + lag], l[-lag:])
    out.append((lag, float(np.mean(z(x) * z(y)))))
best = max(out, key=lambda t: t[1])
print(f"{video.split('/')[-1]}: {n} frames; mouth movement matches the audio best at {best[0]:+d} frames "
      f"({best[0] * 40:+d} ms), correlation {best[1]:.2f} (at 0: {dict(out)[0]:.2f})")
print("   " + " ".join(f"{g:+d}:{c:.2f}" for g, c in out if -8 <= g <= 8))
