"""Speech in: Silero VAD endpointing + Parakeet v3, (endpointing with pre-roll, words-only barge-in).

Runs in the app's own environment (app/pyproject.toml: NeMo, torch 2.8 cu128). The Parakeet checkpoint
is downloaded from Hugging Face on first start (2.5 GB, into HF_HOME); TUTOR_PARAKEET can name a local
.nemo file instead (a glob is fine).
"""
import collections
import ctypes
import gc
import glob
import queue
import re
import threading
import time

import numpy as np

SR = 16000
FRAME = 512                      # Silero's window at 16 kHz (32 ms)
MIN_SILENCE_MS = 350             # shorter = faster turn-taking, more split sentences
PREROLL_S = 0.5                  # audio kept from before the detected start (first syllables)
MAX_UTTERANCE_S = 30
import os
BARGE_IN_S = float(os.environ.get("TUTOR_BARGE_IN_S", "0.8"))   # speech must last this long before it interrupts the
#                                  tutor: long enough that a cough or an "mhm" does not (0.3 cut him off too easily)
PARAKEET = os.environ.get("TUTOR_PARAKEET", "")     # local .nemo file; "" = nvidia/parakeet-tdt-0.6b-v3 from Hugging Face

GERMAN_HINTS = set("der die das und ist nicht ich du wir sie ein eine mit für auf den dem zu von was wie "
                   "kann bitte ja nein auch noch mal mir dir mich dich wenn dann oder aber sehr gut habe hast "
                   "bin bist sind war wo warum wer wieso kannst möchte will über".split())


WORD = re.compile(r"[a-zA-ZäöüÄÖÜß]{2,}")


def guess_lang(text: str) -> str:
    low = text.lower()
    if any(c in low for c in "äöüß"):
        return "de"
    words = [w.strip(".,!?;:") for w in low.split()]
    hits = sum(w in GERMAN_HINTS for w in words)
    return "de" if hits >= max(1, len(words) // 5) else "en"


class Models:
    """Loaded once per server process."""

    def __init__(self):
        from omegaconf import open_dict
        from nemo.collections.asr.models import ASRModel
        from silero_vad import load_silero_vad
        local = sorted(glob.glob(PARAKEET)) if PARAKEET else []
        if local:
            self.asr = ASRModel.restore_from(local[-1], map_location="cuda")
        else:
            self.asr = ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", map_location="cuda")
        dec = self.asr.cfg.decoding
        with open_dict(dec):     # NeMo 2.6.1's CUDA-graph decoder doesn't match the installed cuda-python
            dec.strategy = "greedy_batch"
            dec.greedy.use_cuda_graph_decoder = False
            # Per-word confidence (entropy of the decoder's choices), used to tell words from an instrument:
            # music the recogniser turns into words gets low values. Does not change the text.
            dec.confidence_cfg = {"preserve_frame_confidence": True, "preserve_token_confidence": True,
                                  "preserve_word_confidence": True, "aggregation": "min",
                                  "method_cfg": {"name": "entropy", "entropy_type": "tsallis", "alpha": 0.5,
                                                 "entropy_norm": "exp"}}
        self.asr.change_decoding_strategy(dec)
        self.asr.eval()          # restore leaves training mode on: dropout + SpecAugment
        self.lock = threading.Lock()
        self.load_vad = load_silero_vad
        self.text(np.zeros(SR, dtype=np.float32))    # warm-up
        try:                     # tells the user's voice from the instrument (voiceprint.py)
            from voiceprint import Voiceprint
            self.voice = Voiceprint()
            self.voice.embed(np.zeros(SR, dtype=np.float32))
        except Exception as e:
            print("voiceprint unavailable:", repr(e), flush=True)
            self.voice = None
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def text(self, audio: np.ndarray) -> str:
        return self.hear(audio)[0]

    def hear(self, audio: np.ndarray):
        """(text, confidence): confidence = mean word confidence 0..1, None if there are no words."""
        import torch
        with self.lock:
            hyp = self.asr.transcribe([audio], batch_size=1, verbose=False, return_hypotheses=True)[0]
            # Utterances of many different lengths make PyTorch's allocator keep ever more GPU memory
            # (14 GB seen after an hour, 2026-11-25); the avatar and voice models need that room.
            if torch.cuda.memory_reserved() > 5 << 30:
                torch.cuda.empty_cache()
        text = hyp.text if hasattr(hyp, "text") else hyp
        text = (text or "").strip() if isinstance(text, str) else ""
        wc = [float(c) for c in (getattr(hyp, "word_confidence", None) or [])]
        return text, (round(sum(wc) / len(wc), 3) if wc else None)


class Listener(threading.Thread):
    """One per call. Feed mic PCM with put(); callbacks fire on this thread.

    on_speech(text, conf)  speech has lasted BARGE_IN_S and has words (use it to interrupt the tutor)
    on_utterance(text, t_end, asr_s, conf, audio, voice)   t_end = time.monotonic() when the VAD declared the end,
                           conf = Models.hear() confidence, audio = the utterance (float32, 16 kHz),
                           voice = similarity to the user's voiceprint (None: cannot judge)
    filtering()            true while the instrument sounds: VAD and recogniser then get the stream with
                           steady tones (the drone) removed (tonefilter.py); the filter always runs so it
                           knows the drone from before
    """

    def __init__(self, models: Models, on_speech, on_utterance, filtering=lambda: False):
        super().__init__(daemon=True)
        from silero_vad import VADIterator
        self.m, self.on_speech, self.on_utterance = models, on_speech, on_utterance
        self.vad = VADIterator(models.load_vad(), threshold=0.5, sampling_rate=SR,
                               min_silence_duration_ms=MIN_SILENCE_MS, speech_pad_ms=100)
        self.q = queue.Queue()
        self.muted = False
        self.filtering = filtering
        from tonefilter import ToneFilter
        self.tf = ToneFilter()
        self.pos = 0             # samples received, for tests that replay a recording

    def put(self, pcm16: bytes):
        self.q.put(pcm16)

    def stop(self):
        self.q.put(None)

    def run(self):
        import torch
        buf = np.zeros(0, dtype=np.float32)
        preroll = collections.deque(maxlen=int(PREROLL_S * SR / FRAME))
        speech, announced, check_at = None, False, BARGE_IN_S
        while True:
            item = self.q.get()
            if item is None:
                return
            x = np.frombuffer(item, dtype=np.int16).astype(np.float32) / 32768.0
            self.pos += len(x)
            y = self.tf.process(x)
            if self.muted:
                speech, announced, buf = None, False, buf[:0]
                self.vad.reset_states()
                continue
            buf = np.concatenate([buf, y if self.filtering() else x])
            while len(buf) >= FRAME:
                frame, buf = buf[:FRAME], buf[FRAME:]
                ev = self.vad(torch.from_numpy(frame))
                if speech is None:
                    if ev and "start" in ev:
                        speech, announced, check_at = list(preroll) + [frame], False, BARGE_IN_S
                    else:
                        preroll.append(frame)
                    continue
                speech.append(frame)
                n = (len(speech) - len(preroll)) * FRAME / SR
                if not announced and n >= check_at:
                    # Only words interrupt: an instrument, a cough or a chair is "speech" to the VAD but
                    # gives no text. Look again every 0.4 s while the sound goes on.
                    text, conf = self.m.hear(np.concatenate(speech))
                    if len(WORD.findall(text)) >= 2:
                        announced = True
                        self.on_speech(text, conf)
                    else:
                        check_at = n + 0.4
                if (ev and "end" in ev) or n >= MAX_UTTERANCE_S:
                    t_end = time.monotonic()
                    audio = np.concatenate(speech)
                    speech = None
                    preroll.clear()
                    if n < 0.25:
                        continue
                    t0 = time.monotonic()
                    text, conf = self.m.hear(audio)
                    if text:
                        voice = None
                        if self.m.voice is not None:
                            try:
                                voice = self.m.voice.score(audio)
                            except Exception as e:
                                print("voiceprint:", repr(e), flush=True)
                        self.on_utterance(text, t_end, time.monotonic() - t0, conf, audio, voice)
