"""Streaming Qwen3-TTS worker (TTS side of /opt/tutor/workers/protocol.py).

Start:  cd /opt/tutor/workers/tts_qwen && .venv/bin/python worker.py

Streaming approach: qwen-tts 0.1.1 only exposes whole-utterance generation, so we
call the underlying model's generate() ourselves and attach a forward hook to the
talker. Every talker decode step yields one complete 16-codebook codec frame
(12.5 frames/s = 80 ms of audio). Frames are decoded incrementally with the causal
12 Hz speech-tokenizer decoder (with 72 frames of left context, like upstream's
own chunked_decode) and sent as PCM16 chunks while generation continues.

v2: the autoregressive loop runs through fastgen.FastGenerator (static KV cache, one CUDA
graph replay per codec frame for talker step + code predictor + sampling) instead of HF
generate(); ~4x faster per frame. The hook-based path is still the fallback (TTS_FAST=0, or
unsupported sampling settings).

v3 (2026-11-25): voices. The default model is the Base (voice-clone) model: every request is conditioned on a
fixed reference clip of the tutor's voice (/opt/tutor/voices/<id>/, see its README), in ICL mode (reference
transcript + reference codec codes + speaker embedding in the prompt), so every sentence and clause continues the
same speaker. The CustomVoice preset speakers drifted in pitch between requests (male presets 17-21 % spread of
median F0, a quarter of aiden's utterances >25 % above his median). Prompts are built once per voice at start-up;
the reference codes also serve as the codec decoder's left context for the first chunk. A cloned utterance tends
to start with a pause (0.2-0.9 s, as if after the reference sentence): the start is held back until 30 ms of speech
exist and the silence before it is dropped (80 ms kept), see Engine._gate. An optional pitch check with re-sampling
(TTS_PITCH_GATE=0.8,1.3) is off: it did not help 3 of 4 voices and added ~90 ms to the first audio.
`instruct` is ignored by the Base model. `voice` = a voice id or alias (old preset names map to clara/david);
unknown -> voices/default.txt. TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice runs the preset speakers instead.

Env overrides: TTS_MODEL (HF repo id), TTS_VOICE (default voice), TTS_VOICES_DIR, TTS_NON_STREAMING, TTS_TRIM_LEAD,
TTS_FIRST_CHUNK_FRAMES (default 2 = 160 ms), TTS_CHUNK_FRAMES (default 3 = 240 ms),
TTS_FAST (default 1), TTS_COMPILE (default 1: torch.compile the per-layer function inside the
graphs; inductor cache in TORCHINDUCTOR_CACHE_DIR), TTS_MAX_LEN (talker KV positions incl. prompt,
default 4096).
"""
import os

os.environ.setdefault("HF_HOME", "/opt/tutor/models")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/opt/tutor/models/cache/torchinductor_tts")
os.environ.setdefault("TRITON_CACHE_DIR", "/opt/tutor/models/cache/triton_tts")

import json
import queue
import sys
import threading
import time
import traceback

sys.path.insert(0, "/opt/tutor/workers")
import protocol  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import pitch  # noqa: E402

MODEL_ID = os.environ.get("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
VOICES_DIR = os.environ.get("TTS_VOICES_DIR", "/opt/tutor/voices")
DEFAULT_VOICE = os.environ.get("TTS_VOICE", "").lower()  # "" -> voices/default.txt (Base) or "aiden" (CustomVoice)
# Base model: text input mode of the voice-clone prompt. 0 = upstream default for cloning (text interleaved with the
# reference codes, "dual-track"), 1 = whole text first, then the reference codes.
NON_STREAMING = os.environ.get("TTS_NON_STREAMING", "0") == "1"
FIRST_CHUNK_FRAMES = int(os.environ.get("TTS_FIRST_CHUNK_FRAMES", "2"))
CHUNK_FRAMES = int(os.environ.get("TTS_CHUNK_FRAMES", "3"))
LEFT_CONTEXT_FRAMES = 72  # = decoder transformer sliding window; 25 (upstream chunked_decode) measured 23.6 dB SNR vs
#                            full decode with 3-frame chunks, 72 gives ~41 dB (bf16 noise floor) at the same ~10 ms/call
FAST = os.environ.get("TTS_FAST", "1") == "1"
MAX_LEN = int(os.environ.get("TTS_MAX_LEN", "4096"))
COMPILE = os.environ.get("TTS_COMPILE", "1") == "1"
LANGS = {"en": "english", "de": "german"}
# Base model, start of each utterance (see Engine._gate): drop leading silence, pitch check with re-sampling
TRIM_LEAD = os.environ.get("TTS_TRIM_LEAD", "1") == "1"
_pg = os.environ.get("TTS_PITCH_GATE", "0")  # e.g. "0.8,1.3"; off: measured no gain for 3 of 4 voices, +90 ms TTFA
PITCH_GATE = tuple(float(x) for x in _pg.split(",")) if _pg not in ("", "0") else None  # accepted early-F0 / voice F0
GATE_TRIES = int(os.environ.get("TTS_GATE_TRIES", "3"))
GATE_VOICED_FRAMES = 15   # 10 ms pitch frames of voiced speech needed for the check
GATE_MAX_S = 0.4          # ... or this much audio after the onset
HOLD_CHUNK_FRAMES = 2     # decode granularity while holding (160 ms of audio, ~25 ms of compute)
GATE_BUDGET_S = float(os.environ.get("TTS_GATE_BUDGET", "0.15"))  # no re-sampling after this long (bounds TTFA)
MAX_LEAD_S = 1.2          # never hold more than this waiting for speech
PREROLL_S = 0.08          # kept before the detected onset


def log(*a):
    print(f"[tts_qwen {time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


class Cancelled(Exception):
    pass


class _Retry(Exception):
    pass


class Engine:
    def __init__(self):
        self.ready = threading.Event()
        self.sr = None
        self.voices = []
        self.jobs: "queue.Queue" = queue.Queue()
        self.epoch = 0  # bumped on cancel; jobs/generation from older epochs are dropped
        self.lock = threading.Lock()
        self.conns_waiting_ready = []
        self.cancel_t = 0.0
        self._cur = None  # state of the utterance being generated (used by the hook)

    # ---------------------------------------------------------------- loading
    def load(self):
        from qwen_tts import Qwen3TTSModel

        t0 = time.time()
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False  # decoder input length varies per chunk
        self.tts = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map="cuda:0", dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
        m = self.tts.model
        self.model = m
        st = m.speech_tokenizer.model
        self.decoder = st.decoder
        self.upsample = int(st.get_decode_upsample_rate())
        self.sr = int(st.get_output_sample_rate())
        self.eos = m.config.talker_config.codec_eos_token_id
        self.clone = m.tts_model_type == "base"
        self.aliases = {}
        if self.clone:
            self._load_voices()
            self.instruct_ok = False  # the Base model has no instruction input; `instruct` is ignored
        else:
            self.voices = sorted(self.tts.get_supported_speakers() or [])
            self.instruct_ok = m.tts_model_size not in "0b6"
            self.default_voice = DEFAULT_VOICE or "aiden"
        if self.default_voice not in self.voices:
            raise RuntimeError(f"default voice {self.default_voice} not in {self.voices}")
        m.talker.register_forward_hook(self._talker_hook)
        self.fast = None
        if FAST:
            from fastgen import FastGenerator
            t1 = time.time()
            try:
                fg = FastGenerator(m, max_len=MAX_LEN, compile=COMPILE)
                fg.set_params(self.tts._merge_generate_kwargs())
                fg.capture()
                self.fast = fg
                log(f"captured {len(fg.graphs)} decode graphs (KV buckets {fg.buckets}) in {time.time() - t1:.1f}s")
            except NotImplementedError as e:
                log(f"fast path disabled: {e}")
        log(f"loaded {MODEL_ID} in {time.time() - t0:.1f}s sr={self.sr} voices={self.voices} "
            f"instruct={'yes' if self.instruct_ok else 'no'}")
        # warm-up (CUDA kernels, cuBLAS handles, allocator) in both languages
        for text, lang, ins in (("Hello, this is a warm-up.", "en", ""), ("Hallo, das ist ein Test.", "de", ""),
                                ("Okay, one more.", "en", "Warm and encouraging.")):
            t1 = time.time()
            n = self._synth_blocking(text, lang, ins, self.default_voice, emit=None, epoch=None)
            log(f"warm-up {lang}: {n / self.sr:.2f}s audio in {time.time() - t1:.2f}s")
        # every decoder input length the streaming path can produce (chunk + up to 72 frames of left context),
        # so the first long reply does not pay first-call costs per new shape
        t1 = time.time()
        with torch.inference_mode():
            for n in range(1, LEFT_CONTEXT_FRAMES + max(FIRST_CHUNK_FRAMES, CHUNK_FRAMES) + 1):
                self.decoder(torch.randint(0, 2048, (1, m.config.talker_config.num_code_groups, n), device="cuda"))
        torch.cuda.synchronize()
        log(f"decoder warm-up {time.time() - t1:.1f}s")
        log(f"VRAM allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB "
            f"peak={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
            f"reserved={torch.cuda.memory_reserved() / 2**30:.2f} GiB")
        with self.lock:
            self.ready.set()
            waiting, self.conns_waiting_ready = self.conns_waiting_ready, []
        for c in waiting:
            self.send_ready(c)

    def build_voice(self, folder, cfg):
        """Clone prompt for each reference of a voice, built once: reference codec codes (speech tokenizer) +
        speaker embedding (x-vector) + tokenized transcript; plus the reference's speech level (silence
        detection) and the voice's usual pitch (voice.json f0_hz, else the reference's median F0)."""
        import soundfile as sf
        tts = self.tts
        per_lang = {}
        for lang, ref in cfg["refs"].items():
            wav = os.path.join(folder, ref["wav"])
            item = tts.create_voice_clone_prompt(ref_audio=wav, ref_text=ref["text"], x_vector_only_mode=False)[0]
            y, ysr = sf.read(wav, dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            hop = ysr // 100
            r = np.sqrt((y[:len(y) // hop * hop].reshape(-1, hop) ** 2).mean(1))
            speech = float(np.percentile(r, 90)) * 32767  # level of the reference's speech, PCM16 units
            f0 = (cfg.get("f0_hz") or {}).get(lang) or pitch.median_f0(y, ysr)
            per_lang[lang] = dict(vcp=tts._prompt_items_to_voice_clone_prompt([item]),
                                  ref_ids=tts._tokenize_texts([tts._build_ref_text(ref["text"])])[0],
                                  ref_code=item.ref_code.to("cuda"), onset_rms=speech * 10 ** (-26 / 20), f0=float(f0))
        return per_lang

    def _load_voices(self):
        """Read VOICES_DIR/<id>/voice.json + reference clips (see /opt/tutor/voices/README.md)."""
        self.prompts = {}  # id -> {lang: build_voice() entry}
        for vid in sorted(os.listdir(VOICES_DIR)):
            folder = os.path.join(VOICES_DIR, vid)
            f = os.path.join(folder, "voice.json")
            if not os.path.isfile(f):
                continue
            try:
                cfg = json.load(open(f))
                per_lang = self.build_voice(folder, cfg)
            except Exception as e:  # noqa: BLE001  a broken voice folder must not take the worker down
                log(f"voice {vid}: skipped ({e!r})")
                continue
            self.prompts[vid] = per_lang
            for a in cfg.get("aliases", []):
                self.aliases[a.lower()] = vid
            log(f"voice {vid}: " + ", ".join(f"{k}: ref {v['ref_code'].shape[0] / 12.5:.1f}s f0 {v['f0']:.0f}Hz"
                                             for k, v in per_lang.items()) +
                f" aliases {cfg.get('aliases', [])}")
        self.voices = sorted(self.prompts)
        if not self.voices:
            raise RuntimeError(f"no voices in {VOICES_DIR}")
        d = DEFAULT_VOICE
        if not d:
            try:
                d = open(os.path.join(VOICES_DIR, "default.txt")).read().strip().lower()
            except OSError:
                d = self.voices[0]
        self.default_voice = self.aliases.get(d, d)

    def resolve_voice(self, voice):
        v = (voice or "").lower()
        v = self.aliases.get(v, v)
        if v in self.voices:
            return v
        if voice:
            log(f"unknown voice {voice!r}, using {self.default_voice}")
        return self.default_voice

    def send_ready(self, conn):
        conn.send({"ev": "ready", "sr": self.sr, "voices": self.voices})

    # ------------------------------------------------------------- protocol
    def on_connect(self, conn):
        with self.lock:
            if not self.ready.is_set():
                self.conns_waiting_ready.append(conn)
                return
        self.send_ready(conn)

    def on_message(self, conn, header, payload):
        op = header.get("op")
        if op == "synth":
            self.jobs.put((self.epoch, conn, header))
        elif op == "cancel":
            self.cancel()
        else:
            conn.send({"ev": "error", "msg": f"unknown op {op!r}"})

    def on_disconnect(self, conn):
        self.cancel()

    def cancel(self):
        self.cancel_t = time.time()
        self.epoch += 1  # generation hook sees this on its next step and aborts
        try:
            while True:
                self.jobs.get_nowait()
        except queue.Empty:
            pass

    # ------------------------------------------------------------ synthesis
    def run(self):
        self.ready.wait()
        while True:
            epoch, conn, h = self.jobs.get()
            if epoch != self.epoch or conn.closed.is_set():
                continue
            jid, seq = h.get("id"), h.get("seq")
            text = (h.get("text") or "").strip()
            voice = self.resolve_voice(h.get("voice"))
            t0 = time.time()
            first = [None]

            def emit(pcm: bytes):
                if first[0] is None:
                    first[0] = time.time() - t0
                conn.send({"ev": "audio", "id": jid, "seq": seq}, pcm)

            try:
                n = self._synth_blocking(text, h.get("lang", "en"), h.get("instruct") or "", voice, emit, epoch) \
                    if text else 0
            except Cancelled:
                log(f"cancelled id={jid} seq={seq}: generation stopped {(time.time() - self.cancel_t) * 1000:.0f}ms after cancel")
                continue
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                conn.send({"ev": "error", "msg": f"synth failed id={jid} seq={seq}: {e}"})
                conn.send({"ev": "done", "id": jid, "seq": seq})
                continue
            dt = time.time() - t0
            dur = n / self.sr
            if first[0] is not None:
                log(f"id={jid} seq={seq} ttfa={first[0] * 1000:.0f}ms audio={dur:.2f}s "
                    f"took={dt:.2f}s rtf={dt / max(dur, 1e-6):.2f} voice={voice}"
                    + (f" tries={self.last_info['tries']} f0={self.last_info['f0'] or 0:.0f}" if self.clone else ""))
            if epoch == self.epoch:
                conn.send({"ev": "done", "id": jid, "seq": seq})

    @torch.inference_mode()
    def _synth_blocking(self, text, lang, instruct, voice, emit, epoch):
        tts, m = self.tts, self.model
        language = LANGS.get((lang or "").lower(), "auto")
        input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
        instruct_ids = [None]
        if instruct and self.instruct_ok:
            instruct_ids = [tts._tokenize_texts([tts._build_instruct_text(instruct)])[0]]
        gen_kwargs = tts._merge_generate_kwargs()
        # cap runaway generation: ~12.5 frames/s, speech rarely slower than ~4 chars/s
        gen_kwargs["max_new_tokens"] = min(int(gen_kwargs.get("max_new_tokens", 4096)), 60 + 4 * len(text))

        gate = None
        if self.clone:
            per_lang = self.prompts[voice]
            ref = per_lang.get(lang) or next(iter(per_lang.values()))
            spk = dict(ref_ids=[ref["ref_ids"]], voice_clone_prompt=ref["vcp"], non_streaming_mode=NON_STREAMING)
            # the reference codes precede the new ones in the talker's context, so they are also the
            # decoder's left context for the first chunks (upstream decodes ref + new codes and cuts the ref part)
            ctx = list(ref["ref_code"][-LEFT_CONTEXT_FRAMES:])
            if self.fast is not None and TRIM_LEAD:
                gate = ref
        else:
            spk = dict(instruct_ids=instruct_ids, speakers=[voice], non_streaming_mode=True)
            ctx = []
        tries = GATE_TRIES if (gate is not None and PITCH_GATE) else 1
        self.last_info = {"tries": 0, "f0": None}
        self._t_start = time.time()
        try:
            for attempt in range(tries):
                self._cur = {"frames": list(ctx), "sent": len(ctx), "base": len(ctx), "emit": emit, "epoch": epoch,
                             "samples": 0, "hold": gate is not None, "held": [], "gate": gate, "onset": None,
                             "last_try": attempt == tries - 1}
                self.last_info["tries"] = attempt + 1
                if self.fast is not None:
                    kw = dict(gen_kwargs)
                    max_new = kw.pop("max_new_tokens")
                    gen = self.fast.generate(max_new, input_ids=input_ids, languages=[language], **spk, **kw)
                    try:
                        for frame in gen:
                            self._on_frame(frame)
                        self._flush(final=True)
                    except _Retry:
                        gen.close()
                        continue
                    return self._cur["samples"]
                m.generate(input_ids=input_ids, languages=[language], **spk, **gen_kwargs)
                self._flush(final=True)
                return self._cur["samples"]
            raise RuntimeError("unreachable")
        finally:
            self._cur = None

    def _talker_hook(self, module, args, output):
        cur = self._cur
        if cur is None:
            return
        if cur["epoch"] is not None and cur["epoch"] != self.epoch:
            raise Cancelled()
        codes = output.hidden_states[1]  # (B, 16) codec frame decided in this step, None at prefill
        if codes is None:
            return
        frame = codes[0]
        if int(frame[0]) == self.eos:
            return
        self._on_frame(frame)

    def _on_frame(self, frame):
        cur = self._cur
        if cur["epoch"] is not None and cur["epoch"] != self.epoch:
            raise Cancelled()
        cur["frames"].append(frame)
        pending = len(cur["frames"]) - cur["sent"]
        if cur["hold"]:
            n = HOLD_CHUNK_FRAMES
        else:
            n = FIRST_CHUNK_FRAMES if cur["samples"] == 0 else CHUNK_FRAMES
        if pending >= n:
            self._flush()

    def _flush(self, final=False):
        cur = self._cur
        frames, sent = cur["frames"], cur["sent"]
        n_new = len(frames) - sent
        if n_new > 0:
            start = max(0, sent - LEFT_CONTEXT_FRAMES)
            codes = torch.stack(frames[start:], dim=0).T.unsqueeze(0)  # (1, 16, T)
            wav = self.decoder(torch.clamp(codes, min=0))[0, 0]
            wav = wav[(sent - start) * self.upsample:]
            pcm = (wav.float().clamp(-1, 1) * 32767.0).round().to(torch.int16).cpu().numpy()
            cur["sent"] = len(frames)
        elif not (final and cur["hold"]):
            return
        else:
            pcm = np.zeros(0, np.int16)
        if cur["hold"]:
            cur["held"].append(pcm)
            pcm = self._gate(final)
            if pcm is None:
                return
        self._emit(pcm)

    def _emit(self, pcm):
        cur = self._cur
        if len(pcm) == 0:
            return
        cur["samples"] += len(pcm)
        if cur["emit"] is not None:
            if cur["epoch"] is not None and cur["epoch"] != self.epoch:
                raise Cancelled()
            cur["emit"](pcm.tobytes())

    def _gate(self, final):
        """Start of an utterance (Base model): hold the audio back until speech starts, drop the leading silence
        (the clone tends to begin with a 0.2-0.7 s pause after the reference) and, once ~0.15 s of voiced speech
        exists, compare its pitch with the voice's usual pitch; far off (the "different, higher voice") ->
        _Retry (new sample), else release the held audio. Returns the PCM to emit or None to keep holding."""
        cur, g = self._cur, self._cur["gate"]
        a = np.concatenate(cur["held"])
        if cur["onset"] is None:
            hop = self.sr // 100
            nwin = len(a) // hop
            if nwin:
                r = np.sqrt((a[:nwin * hop].astype(np.float32).reshape(nwin, hop) ** 2).mean(1))
                # speech = 3 consecutive 10 ms windows above the threshold (a lone click at the start is not)
                above = r > g["onset_rms"]
                run = above[:-2] & above[1:-1] & above[2:] if len(above) >= 3 else np.zeros(0, bool)
                on = np.nonzero(run)[0]
                if len(on):
                    cur["onset"] = int(on[0]) * hop
            if cur["onset"] is None:
                if final or len(a) > MAX_LEAD_S * self.sr:
                    return self._release(a, max(0, len(a) - int(PREROLL_S * self.sr)) if not final else 0)
                return None
        voiced = pitch.f0_track(a[cur["onset"]:], self.sr) if PITCH_GATE else None
        since = (len(a) - cur["onset"]) / self.sr
        if voiced is None:
            return self._release(a, cur["onset"])
        if not (final or len(voiced) >= GATE_VOICED_FRAMES or since >= GATE_MAX_S):
            return None
        f = float(np.median(voiced)) if len(voiced) >= 5 else float("nan")
        self.last_info["f0"] = f
        lo, hi = PITCH_GATE
        if (f == f and not (lo * g["f0"] <= f <= hi * g["f0"]) and not cur["last_try"]
                and time.time() - self._t_start < GATE_BUDGET_S):
            raise _Retry()
        return self._release(a, cur["onset"])

    def _release(self, a, onset):
        cur = self._cur
        cur["hold"] = False
        return a[max(0, onset - int(PREROLL_S * self.sr)):]


def main():
    eng = Engine()

    def loader():
        try:
            eng.load()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            log("model load failed; exiting")
            os._exit(1)

    threading.Thread(target=loader, name="tts-load", daemon=True).start()
    threading.Thread(target=eng.run, name="tts-synth", daemon=True).start()
    protocol.serve("tts_qwen", eng.on_connect, eng.on_message, eng.on_disconnect)


if __name__ == "__main__":
    main()
