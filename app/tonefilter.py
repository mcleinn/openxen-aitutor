"""Remove sounds that stay at one pitch (a drone, held notes) from the microphone stream, causally.

Per frequency bin the filter tracks the lowest level of the last HOLD_S seconds. A drone never drops, so
that floor is the drone; speech comes and goes and rises far above it. The floor is subtracted (spectral
subtraction with a gain floor). Measured on the recordings of 6 Dec: the recogniser heard "Just up for a
moment" in the raw audio and "Just stop for a moment" after this filter. It does not remove piano attacks;
those are told apart by the speaker's voiceprint (voiceprint.py).

Streaming: feed any number of samples, get the same number back, delayed by N_FFT - HOP samples (112 ms).
"""
import collections

import numpy as np

SR = 16000
N_FFT = 2048          # 128 ms: bins of 7.8 Hz, fine enough to separate a drone's harmonics from a voice
HOP = 256
HOLD_S = 1.5
OVER = 2.0            # subtract this multiple of the floor
GMIN = 0.05           # never attenuate more than this (keeps the result natural for the recogniser)


class ToneFilter:
    def __init__(self):
        self.win = np.hanning(N_FFT).astype(np.float32)
        self.inp = np.zeros(N_FFT, np.float32)          # the last N_FFT input samples
        self.fill = 0                                    # new samples since the last frame
        self.pending = np.zeros(0, np.float32)
        self.ola = np.zeros(N_FFT, np.float32)
        self.norm = np.zeros(N_FFT, np.float32)
        self.smooth = None
        self.hist = collections.deque(maxlen=max(1, int(HOLD_S * SR / HOP)))
        self.out = collections.deque()

    def _frame(self):
        X = np.fft.rfft(self.inp * self.win)
        P = (X.real ** 2 + X.imag ** 2).astype(np.float32)
        self.smooth = P if self.smooth is None else 0.6 * self.smooth + 0.4 * P
        self.hist.append(self.smooth)
        floor = np.min(np.stack(self.hist), axis=0)
        g = np.sqrt(np.maximum(1.0 - OVER * floor / np.maximum(P, 1e-12), GMIN ** 2))
        y = np.fft.irfft(X * g, n=N_FFT).astype(np.float32) * self.win
        self.ola += y
        self.norm += self.win ** 2
        done = self.ola[:HOP] / np.maximum(self.norm[:HOP], 1e-6)
        self.ola = np.concatenate([self.ola[HOP:], np.zeros(HOP, np.float32)])
        self.norm = np.concatenate([self.norm[HOP:], np.zeros(HOP, np.float32)])
        self.out.append(done)

    def process(self, x):
        x = np.asarray(x, np.float32)
        i = 0
        while i < len(x):
            n = min(HOP - self.fill, len(x) - i)
            self.inp = np.concatenate([self.inp[n:], x[i:i + n]])
            self.fill += n
            i += n
            if self.fill == HOP:
                self.fill = 0
                self._frame()
        self.pending = np.concatenate([self.pending, *self.out]) if self.out else self.pending
        self.out.clear()
        y, self.pending = self.pending[:len(x)], self.pending[len(x):]
        if len(y) < len(x):                              # only at the very start
            y = np.concatenate([np.zeros(len(x) - len(y), np.float32), y])
        return y
