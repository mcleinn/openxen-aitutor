"""Is this the user's voice? Speaker embeddings (NVIDIA TitaNet) against a profile learnt from the user.

While the instrument sounds, the recogniser turns piano and drone into words, and its confidence does not
tell them from the user (6 Dec, Pixel phone: the user's correctly recognised "Can you stop for a moment?"
scored 0.15-0.30, the piano's "Yeah." 0.0, the tutor's clear echo 0.22). The voiceprint does: over 248
recorded clips the user's sentences scored 0.3-0.7 against the profile, the tutor's echo under 0.11 and
almost all piano words under 0.3. Under about a second of audio the score means little, so short
utterances are not judged by it (see server.py).

The profile (logs/voiceprint.npz, private: it is biometric) is the mean embedding of utterances that were
clearly the user: recognised with high confidence, several words, no instrument sounding, the tutor silent.
"""
import os
import threading

import numpy as np

ROOT = os.environ.get("TUTOR_ROOT", "/opt/tutor")
PROFILE = os.path.join(ROOT, "logs", "voiceprint.npz")
MODEL = "nvidia/speakerverification_en_titanet_large"
SR = 16000
MIN_S = 1.0             # shorter utterances are not judged (score unreliable)
READY_N = 5             # utterances learnt before the profile is used
MAX_N = 200             # then a running mean that follows slow changes (another phone, another room)


class Voiceprint:
    def __init__(self):
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        self.m = EncDecSpeakerLabelModel.from_pretrained(MODEL, map_location="cuda").eval()
        self.lock = threading.Lock()
        self.sum, self.n = None, 0
        try:
            d = np.load(PROFILE)
            self.sum, self.n = d["sum"].astype(np.float32), int(d["n"])
        except Exception:
            pass

    def embed(self, audio):
        import torch
        x = np.asarray(audio, np.float32)
        if len(x) < SR // 2:
            x = np.pad(x, (0, SR // 2 - len(x)))
        with self.lock, torch.inference_mode():
            s = torch.from_numpy(x)[None].cuda()
            _, e = self.m.forward(input_signal=s, input_signal_length=torch.tensor([s.shape[1]], device="cuda"))
        e = e[0].float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    @property
    def ready(self):
        return self.n >= READY_N

    def score(self, audio):
        """Cosine similarity to the profile, or None if it cannot judge (no profile yet, too short)."""
        if not self.ready or len(audio) < MIN_S * SR:
            return None
        ref = self.sum / (np.linalg.norm(self.sum) + 1e-9)
        return float(self.embed(audio) @ ref)

    def learn(self, audio):
        if len(audio) < 1.5 * SR:
            return
        e = self.embed(audio)
        with self.lock:
            if self.sum is None:
                self.sum, self.n = e, 1
            elif self.n >= MAX_N:
                self.sum = self.sum * (1 - 1 / MAX_N) + e
            else:
                self.sum, self.n = self.sum + e, self.n + 1
            tmp = PROFILE + ".tmp.npz"
            np.savez(tmp, sum=self.sum, n=self.n)
            os.replace(tmp, PROFILE)
