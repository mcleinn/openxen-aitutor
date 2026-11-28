"""Small numpy pitch tools for the TTS worker and voices/make_voice.py (no extra dependencies).

f0_track: normalized autocorrelation per 40 ms frame (10 ms hop) on 12 kHz audio; a frame is voiced when its
autocorrelation peak is >= 0.6 and it is within 30 dB of the loudest frame. The lag is the smallest one whose
peak reaches 0.9 x the best peak (avoids the sub-octave picks of a plain argmax). Agrees with Praat's AC pitch
on the tutor's TTS output (see README in /opt/tutor/voices).
"""
import numpy as np

SR = 12000


def _resample(x, sr):
    if sr == SR:
        return x.astype(np.float32)
    if sr == 24000:  # the worker's rate: cheap 2:1 decimation with a short low-pass
        k = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], np.float32)
        return np.convolve(x.astype(np.float32), k, "same")[::2]
    from scipy.signal import resample_poly
    return resample_poly(x.astype(np.float32), SR, sr).astype(np.float32)


def f0_track(x, sr, fmin=60.0, fmax=500.0, thr=0.6):
    """-> array of F0 (Hz) for voiced frames only."""
    y = _resample(np.asarray(x), sr)
    win, hop = int(0.04 * SR), int(0.01 * SR)
    if len(y) < win:
        return np.zeros(0)
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx]
    fr = fr - fr.mean(1, keepdims=True)
    rms = np.sqrt((fr ** 2).mean(1))
    loud = rms > rms.max() * 10 ** (-30 / 20) if rms.max() > 0 else np.zeros(n, bool)
    w = np.hanning(win).astype(np.float32)
    nfft = 1 << (2 * win - 1).bit_length()
    F = np.fft.rfft(fr * w, nfft)
    ac = np.fft.irfft(np.abs(F) ** 2, nfft)[:, :win]
    aw = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2, nfft)[:win]  # window autocorrelation correction (Boersma)
    ac = ac / np.maximum(ac[:, :1], 1e-12) / np.maximum(aw / aw[0], 1e-3)
    lo, hi = int(SR / fmax), min(int(SR / fmin), win - 2)
    seg = ac[:, lo:hi + 1]
    best = seg.max(1)
    out = []
    for i in np.nonzero(loud & (best >= thr))[0]:
        s = seg[i]
        # local maxima reaching 0.9 x best; take the smallest lag
        pk = np.nonzero((s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] >= 0.9 * best[i]))[0] + 1
        j = pk[0] if len(pk) else int(np.argmax(s))
        if 0 < j < len(s) - 1:  # parabolic interpolation
            a, b, c = s[j - 1], s[j], s[j + 1]
            d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        else:
            d = 0.0
        out.append(SR / (lo + j + d))
    return np.array(out)


def median_f0(x, sr, min_frames=5):
    f = f0_track(x, sr)
    return float(np.median(f)) if len(f) >= min_frames else float("nan")
