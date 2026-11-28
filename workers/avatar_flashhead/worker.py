"""Streaming talking-head avatar worker around SoulX-FlashHead (Lite model).

Protocol: see /opt/tutor/workers/protocol.py ("Avatar worker").

How it works
------------
* FlashHead Lite is a 1.3B Wan-style DiT working on LTX-VAE latents (8x temporal, 32x spatial).
  One generation call denoises `n_lat` latents (= 1 + 8*(n_lat-1) frames) of which the first
  2 latents (9 frames) are the "motion frames" carried over from the previous call; the rest are
  new.  Upstream always uses n_lat=5 -> 24 new frames (0.96 s of audio) per call.  The model is
  length-agnostic (3D RoPE, audio cross-attention per latent), so we also run n_lat=3 (8 new
  frames) and n_lat=4 (16).  Per turn the chunk sizes ramp FH_RAMP (8,16) then FH_CHUNK_FRAMES
  (24).  The first chunk starts as soon as FH_FIRST_MIN_FRAMES (4 = 160 ms) of audio are in: it
  generates 8 frames with the missing tail padded by silence, emits only the frames it has audio
  for, and the next chunk continues from there (motion latents re-encoded from the 9 frames that
  end at the last emitted frame).  Frames are sent before the motion re-encode.
* Audio features: wav2vec2-base over a fixed FH_AUDIO_CTX_S window that ends at the end of the
  chunk (+ optional FH_LOOKAHEAD_FRAMES of future audio; upstream uses none).
* Idle: at load time we generate ~30 s of the character "listening" (FH_IDLE_MODE=live, see
  IdleBuilder below: silent audio, head-pose shifts steered through the reference latent, best-of-N
  sampler seeds per chunk for still lips / sharpness / irregular blinks), close it into a seamless
  loop, pre-encode it to JPEG and precompute the VAE motion latents of every loop position.  The
  loop is cached under FH_IDLE_CACHE_DIR/<hash of image + settings>/, so later loads of the same
  character skip the generation.  FH_IDLE_MODE=legacy is the old short silent ping-pong loop.
  Idle costs no GPU.  A speech turn starts from the motion latents of the
  idle frame that was on screen, so idle -> speech does not jump.  After a turn the model
  generates a short silent continuation which is cross-faded into the closest idle-loop frame;
  idle emission resumes when the turn's frames have finished playing (estimated in wall time).
* Pose "busy" (op {"op":"pose","name":"busy"|""}, FH_BUSY=0 disables): a second idle loop in which
  the character looks down and slightly aside, as if handling something on the desk (see "busy
  pose" below).  Its reference latent also replaces y for speech generated while the pose is
  busy, so the head stays down while the lips move.  Switching pose happens while idle, with a
  computed ~0.9 s transition (the same head warp applied gradually to the normal loop's frames,
  flow-morphed into the busy loop; no GPU).  A speech turn keeps the pose that was on screen when
  it started; a pose change during a turn is carried out after it.  The busy loop is cached like
  the normal one.
"""
import os
import sys
import math
import time
import queue
import threading
import types
import hashlib
import json as _json
import shutil
import subprocess as _sp
import traceback

os.environ.setdefault("HF_HOME", "/opt/tutor/models")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("XDG_CACHE_HOME", "/opt/tutor/models/cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/opt/tutor/models/cache/torchinductor")
os.environ.setdefault("TRITON_CACHE_DIR", "/opt/tutor/models/cache/triton")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import cv2

sys.path.insert(0, "/opt/tutor/workers")
import protocol  # noqa: E402

UPSTREAM = os.environ.get("FH_UPSTREAM", "/opt/tutor/third_party/SoulX-FlashHead")
CKPT_DIR = os.environ.get("FH_CKPT_DIR", "/opt/tutor/models/SoulX-FlashHead-1_3B")
W2V_DIR = os.environ.get("FH_WAV2VEC_DIR", "/opt/tutor/models/wav2vec2-base-960h")
DEFAULT_CHARACTER = os.environ.get("FH_DEFAULT_CHARACTER", "")

FIRST_MIN = int(os.environ.get("FH_FIRST_MIN_FRAMES", "4"))     # start the first chunk once this much audio is in
# Frames generated per model call for the 1st, 2nd, ... chunk of a turn; after the ramp every
# chunk is FH_CHUNK_FRAMES.  All multiples of 8.  Small chunks cut latency but every chunk
# boundary re-encodes the motion frames through the VAE, so a turn made only of 8-frame chunks
# visibly softens after ~2 s; a short ramp into 24-frame chunks (upstream size) stays sharp.
RAMP = [int(x) for x in os.environ.get("FH_RAMP", "8,16").split(",") if x.strip()]
CHUNK = int(os.environ.get("FH_CHUNK_FRAMES", "24"))
MAX_CHUNK = max([CHUNK] + RAMP)
STEPS = int(os.environ.get("FH_STEPS", "4"))                     # distilled model: 4 (upstream); 2 is ~35 ms faster per chunk but blurs badly
LOOKAHEAD = int(os.environ.get("FH_LOOKAHEAD_FRAMES", "0"))      # future audio frames per chunk
AUDIO_CTX_S = float(os.environ.get("FH_AUDIO_CTX_S", "8"))       # wav2vec context window
COMPILE = os.environ.get("FH_COMPILE", "1") == "1"
COMPILE_MODE = os.environ.get("FH_COMPILE_MODE", "default")      # DiT: default | reduce-overhead | max-autotune-no-cudagraphs
CUDNN_BENCH = os.environ.get("FH_CUDNN_BENCHMARK", "1") == "1"
JPEG_Q = int(os.environ.get("FH_JPEG_QUALITY", "85"))
SEED = int(os.environ.get("FH_SEED", "42"))
COLOR_CORR = float(os.environ.get("FH_COLOR_CORRECTION", "1.0"))
IDLE_MODE = os.environ.get("FH_IDLE_MODE", "live")              # live | legacy (short silent ping-pong)
IDLE_CHUNKS = int(os.environ.get("FH_IDLE_CHUNKS", "4"))         # legacy mode: x24 frames before ping-pong
IDLE_NOISE = float(os.environ.get("FH_IDLE_NOISE", "0.0"))      # amplitude of idle "room tone" (driving audio)
IDLE_CACHE = os.environ.get("FH_IDLE_CACHE_DIR", "/opt/tutor/models/flashhead_idle")  # "" = no cache
BRIDGE = os.environ.get("FH_BRIDGE", "1") == "1"                 # model-generated speech->idle bridge
FADE = 8                                                         # cross-fade length (frames)

FPS, SR, SPF = 25, 16000, 640          # samples per frame
H = W = 512
MOTION_FRAMES = 9                      # 2 latents
assert all(c % 8 == 0 and 8 <= c <= 32 for c in RAMP + [CHUNK]) and 1 <= FIRST_MIN


def log(*a):
    print(time.strftime("%H:%M:%S"), "[avatar_flashhead]", *a, flush=True)


# ----------------------------------------------------------------------------- upstream import
def _install_stubs():
    """Upstream imports xfuser (multi-GPU only) and mediapipe (optional face crop) at module level.
    Neither is needed for single-GPU Lite inference, so provide inert stand-ins."""
    try:
        import xfuser.core.distributed  # noqa: F401
    except Exception:
        xf = types.ModuleType("xfuser")
        core = types.ModuleType("xfuser.core")
        dist = types.ModuleType("xfuser.core.distributed")
        lca = types.ModuleType("xfuser.core.long_ctx_attention")
        dist.get_sequence_parallel_rank = lambda: 0
        dist.get_sequence_parallel_world_size = lambda: 1
        dist.get_sp_group = lambda: None

        class _NoUSP:
            def __init__(self, *a, **k):
                raise RuntimeError("sequence parallel not available")
        lca.xFuserLongContextAttention = _NoUSP
        xf.core, core.distributed, core.long_ctx_attention = core, dist, lca
        sys.modules.update({"xfuser": xf, "xfuser.core": core, "xfuser.core.distributed": dist,
                            "xfuser.core.long_ctx_attention": lca})
    try:
        import mediapipe  # noqa: F401
    except Exception:
        fc = types.ModuleType("flash_head.utils.facecrop")

        def process_image(*a, **k):
            raise RuntimeError("face crop needs mediapipe (not installed)")
        fc.process_image = process_image
        sys.modules["flash_head.utils.facecrop"] = fc


# ----------------------------------------------------------------------------- engine
class Engine:
    """Owns the FlashHead pipeline. Only ever used from the generation thread."""

    def __init__(self):
        import torch
        self.torch = torch
        sys.path.insert(0, UPSTREAM)
        _install_stubs()
        import torch._dynamo
        torch._dynamo.config.automatic_dynamic_shapes = False   # one static graph per chunk size
        torch._dynamo.config.cache_size_limit = 32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = CUDNN_BENCH
        import flash_head.src.pipeline.flash_head_pipeline as fhp
        # load the DiT straight into bf16 (the checkpoint is fp32, 6 GB): halves the RAM peak
        from flash_head.src.modules.flash_head_model import WanModelAudioProject
        _orig = WanModelAudioProject.from_pretrained.__func__
        WanModelAudioProject.from_pretrained = classmethod(
            lambda cls, *a, **k: _orig(cls, *a, **{"torch_dtype": torch.bfloat16, **k}))
        from flash_head.utils.utils import match_and_blend_colors_torch
        self.color_match = match_and_blend_colors_torch
        fhp.COMPILE_MODEL = False           # compiled below with a selectable mode
        fhp.COMPILE_VAE = COMPILE
        t0 = time.time()
        self.p = fhp.FlashHeadPipeline(checkpoint_dir=CKPT_DIR, model_type="lite",
                                       wav2vec_dir=W2V_DIR, device="cuda")
        if COMPILE:
            self.p.model = torch.compile(self.p.model, mode=None if COMPILE_MODE == "default" else COMPILE_MODE)
        self.p.audio_encoder.eval()
        log(f"pipeline loaded in {time.time() - t0:.1f}s")
        self.zero_motion = None

    # -- character
    def prepare(self, image_path):
        p = self.p
        p.prepare_params(cond_image_path_or_dir=image_path, target_size=(H, W), frame_num=33,
                         motion_frames_num=MOTION_FRAMES, sampling_steps=STEPS, seed=SEED, shift=5.0,
                         color_correction_strength=COLOR_CORR, use_face_crop=False)
        self.y = {n: p.ref_img_latent[:, :n].unsqueeze(0).contiguous() for n in (3, 4, 5)}
        self.t_cur = [(t[:, None, None, None] / 1000).to(p.param_dtype) for t in p.timesteps]

    # -- audio
    def audio_embedding(self, window, n_frames, lookahead):
        """window: float32 audio of exactly AUDIO_CTX_S seconds ending `lookahead` frames after
        the chunk.  Returns [1, n_frames, 5, 12, 768] like upstream get_audio_embedding."""
        torch = self.torch
        emb = self.p.preprocess_audio(window, sr=SR, fps=FPS)          # [S, 12, 768]
        S = emb.shape[0]
        end = S - lookahead
        idx = torch.arange(end - n_frames, end).unsqueeze(1) + (torch.arange(5) - 2).unsqueeze(0)
        idx = idx.clamp(0, S - 1)
        return emb[idx.to(emb.device)][None].contiguous()

    # -- one generation call
    def generate(self, audio_emb, n_lat, motion_latent, abort=None, y=None):
        """Returns (decoded video [1,3,F,H,W], frames uint8 [F,H,W,3] on GPU), both incl. motion frames.
        y: reference latent to use instead of the character's own (pose "busy")."""
        torch, p = self.torch, self.p
        if y is None:
            y = self.y[n_lat]
        with torch.no_grad():
            m = motion_latent.shape[1]
            x = torch.randn(p.config.out_dim, n_lat, p.lat_h, p.lat_w, dtype=p.param_dtype,
                            device=p.device, generator=p.generator)
            ctx = audio_emb.to(p.device)
            for i in range(len(p.timesteps) - 1):
                x[:, :m] = motion_latent
                flow = p.model(x=x.unsqueeze(0), timestep=p.timesteps[i], context=ctx, y=y)[0]
                x0 = x - flow * self.t_cur[i]
                t1 = self.t_cur[i + 1]
                x = (1 - t1) * x0 + t1 * torch.randn(x0.size(), dtype=x0.dtype, device=p.device,
                                                     generator=p.generator)
                if abort is not None and abort():
                    return None, None
            x[:, :m] = motion_latent
            video = p.vae.decode(x)                                    # [1,3,F,H,W] in [-1,1]
            if COLOR_CORR > 0:
                video = self.color_match(video, p.original_color_reference, COLOR_CORR)
            frames = ((video[0].float() + 1) * 127.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0)
            return video, frames

    def motion_from(self, video, end):
        """Motion latent for continuing after frame `end` (exclusive) of a decoded video."""
        with self.torch.no_grad():
            return self.p.vae.encode(video[:, :, end - MOTION_FRAMES:end])

    def encode_motion(self, frames_rgb):
        """frames_rgb: list of 9 uint8 HxWx3 -> motion latent [128, 2, 16, 16]."""
        torch, p = self.torch, self.p
        a = torch.from_numpy(np.stack(frames_rgb)).to(p.device)
        t = a.permute(3, 0, 1, 2).unsqueeze(0).to(p.param_dtype) / 127.5 - 1.0
        with torch.no_grad():
            return p.vae.encode(t)

    def initial_motion(self):
        return self.p.ref_img_latent[:, :1].clone()


# ----------------------------------------------------------------------------- helpers
def jpeg(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    return buf.tobytes()


def thumb(rgb):
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


def blend(a, b, alpha):
    return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0)


def load_image(path):
    if path.lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".avi")):
        cap = cv2.VideoCapture(path)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"cannot read video {path}")
        out = os.path.join("/opt/tutor/models/cache", "flashhead_char_from_video.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, fr)
        return out
    if not os.path.exists(path):
        raise RuntimeError(f"character not found: {path}")
    return path


class Idle:
    """A seamless loop of idle frames (JPEG + thumbnails + motion latents per position).  RGB frames
    are decoded from the JPEGs on demand (only needed for the few cross-fade frames)."""

    def __init__(self, jpgs, motion, name="", landmarks=None):
        self.jpg, self.motion = jpgs, motion
        self.name, self.landmarks = name, landmarks      # pose name ("" = normal), 68 face points or None
        self.n = len(jpgs)
        self.thumbs = np.stack([thumb(self.frame(i)) for i in range(self.n)])

    def frame(self, i):
        return cv2.cvtColor(cv2.imdecode(np.frombuffer(self.jpg[i % self.n], np.uint8), cv2.IMREAD_COLOR),
                            cv2.COLOR_BGR2RGB)

    def nearest(self, rgb):
        return self.nearest_d(rgb)[0]

    def nearest_d(self, rgb):
        d = ((self.thumbs - thumb(rgb)[None]) ** 2).mean(axis=(1, 2))
        j = int(np.argmin(d))
        return j, float(d[j])


# ----------------------------------------------------------------------------- live idle loop
# What drives idle motion in FlashHead: the only conditioning is (audio features, reference latent
# y, motion latents) plus the sampler noise.  With silent audio, blinks and gaze shifts come from
# the sampler noise (same seed -> blinks at the same frames whatever the audio), while the head
# pose is anchored to the reference latent y: the head follows a warped reference within ~0.5 s.
# Any audio energy (noise, quiet/muffled speech, breathing) also moves the lips, so the idle loop
# is generated from silence, and life is added by (1) steering y with a slow, periodic schedule of
# small head-pose shifts (warped reference, head region only), (2) picking per chunk the best of a
# few sampler seeds: lips still, sharp, blinks on an irregular 2-6 s schedule (with a mild boost of
# the sampler noise over the eyes when a character rarely blinks on its own).
IDLE_SECONDS = float(os.environ.get("FH_IDLE_SECONDS", "30"))       # live loop length
IDLE_CANDS = int(os.environ.get("FH_IDLE_CANDIDATES", "3"))          # seeds tried per chunk
IDLE_BLINK_CANDS = int(os.environ.get("FH_IDLE_BLINK_CANDIDATES", "8"))  # max seeds when a blink is due
IDLE_SWAY = float(os.environ.get("FH_IDLE_SWAY", "1.0"))             # head-pose shift amplitude (0 = off)
IDLE_BLINK_BOOST = float(os.environ.get("FH_IDLE_BLINK_BOOST", "1.3"))   # eye-region noise gain for blink tries
IDLE_BLINK_MIN = float(os.environ.get("FH_IDLE_BLINK_MIN_S", "2.0"))
IDLE_BLINK_MAX = float(os.environ.get("FH_IDLE_BLINK_MAX_S", "6.0"))
IDLE_MOTION_STRIDE = max(1, int(os.environ.get("FH_IDLE_MOTION_STRIDE", "2")))  # encode motion latents every n-th loop frame
LANDMARK_PY = os.environ.get("FH_LANDMARK_PYTHON", "/opt/tutor/workers/landmarks/.venv/bin/python")

LANDMARK_SCRIPT = r'''
import json, os, sys
os.environ.setdefault("TORCH_HOME", "/opt/tutor/models/torch")
import numpy as np, face_alignment
from PIL import Image
img = np.array(Image.open(sys.argv[1]).convert("RGB").resize((int(sys.argv[2]), int(sys.argv[2]))))
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=False)
pts = fa.get_landmarks_from_image(img)
big = max(pts, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1])) if pts else None
print("LM" + json.dumps(None if big is None else big[:, :2].round(1).tolist()))
'''


def start_landmarks(image_path):
    """Start the 68-point landmark detector (face_alignment, CPU, other venv) in the background."""
    if not os.path.exists(LANDMARK_PY):
        return None
    try:
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="")
        return _sp.Popen([LANDMARK_PY, "-I", "-c", LANDMARK_SCRIPT, image_path, str(H)], stdout=_sp.PIPE,
                         stderr=_sp.DEVNULL, text=True, env=env, start_new_session=True)
    except Exception:
        return None


def finish_landmarks(proc, timeout=120):
    if proc is None:
        return None
    try:
        out, _ = proc.communicate(timeout=timeout)
        for line in out.splitlines():
            if line.startswith("LM"):
                return _json.loads(line[2:])
    except Exception:
        proc.kill()
    return None


class FaceRegions:
    """Eye / mouth / face boxes and a soft head mask, from 68 landmarks (or a centred-portrait guess)."""

    def __init__(self, pts):
        self.from_landmarks = pts is not None
        if pts is None:      # centred portrait guess
            pts = None
            fx0, fx1, fy0, fy1 = 0.30 * W, 0.70 * W, 0.38 * H, 0.75 * H
            self.eyes = [(int(0.34 * W), int(0.46 * W), int(0.45 * H), int(0.51 * H)),
                         (int(0.54 * W), int(0.66 * W), int(0.45 * H), int(0.51 * H))]
            self.mouth = (int(0.40 * W), int(0.60 * W), int(0.62 * H), int(0.72 * H))
        else:
            p = np.asarray(pts, np.float32)
            jaw, brows = p[0:17], p[17:27]
            fx0, fx1 = jaw[:, 0].min(), jaw[:, 0].max()
            fy1 = jaw[:, 1].max()
            fy0 = brows[:, 1].min()
            self.eyes = []
            for a, b in ((36, 42), (42, 48)):
                e = p[a:b]
                ew = np.ptp(e[:, 0])
                self.eyes.append((int(e[:, 0].min() - 0.1 * ew), int(e[:, 0].max() + 0.1 * ew) + 1,
                                  int(e[:, 1].min() - 0.25 * ew), int(e[:, 1].max() + 0.2 * ew) + 1))
            m = p[48:60]
            mw = np.ptp(m[:, 0])
            self.mouth = (int(m[:, 0].min() - 0.15 * mw), int(m[:, 0].max() + 0.15 * mw) + 1,
                          int(m[:, 1].min() - 0.2 * mw), int(m[:, 1].max() + 0.25 * mw) + 1)
        fw, fh = fx1 - fx0, fy1 - fy0
        self.face = tuple(int(np.clip(v, 0, lim)) for v, lim in
                          ((fx0, W), (fx1, W), (fy0 - 0.15 * fh, H), (fy1, H)))
        self.fw, self.fh = fw, fh
        # soft mask over head + hair + neck; the pose warp is applied only inside it
        m = np.zeros((H, W), np.float32)
        cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2 - 0.15 * fh
        cv2.ellipse(m, (int(cx), int(cy)), (int(0.5 * fw + 0.35 * fw), int(0.5 * fh + 0.6 * fh)), 0, 0, 360, 1.0, -1)
        neck = np.zeros_like(m)
        cv2.rectangle(neck, (int(cx - 0.35 * fw), int(fy1 - 0.1 * fh)), (int(cx + 0.35 * fw), int(fy1 + 0.45 * fh)), 1.0, -1)
        m = np.maximum(m, neck)
        self.mask = cv2.GaussianBlur(m, (0, 0), 0.12 * fw)[..., None]
        self.pivot = (float(cx), float(fy1 + 0.35 * fh))

    def eye_latent_cells(self):
        x0 = min(e[0] for e in self.eyes) // 32
        x1 = (max(e[1] for e in self.eyes) - 1) // 32
        y0 = min(e[2] for e in self.eyes) // 32
        y1 = (max(e[3] for e in self.eyes) - 1) // 32
        return y0, y1 + 1, x0, x1 + 1


class FrameProbe:
    """Cheap per-frame measurements against the reference image (alignment, eye openness, mouth, sharpness)."""

    def __init__(self, ref_rgb, reg):
        self.reg = reg
        g = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
        x0, x1, y0, y1 = reg.face
        self.ref_face = g[y0:y1, x0:x1].astype(np.float32)
        self.win = cv2.createHanningWindow(self.ref_face.shape[::-1], cv2.CV_32F)
        # dark-pixel threshold per eye: iris/pupil/lash pixels of the open reference eye
        self.eye_thr = []
        for (a, b, c, d) in reg.eyes:
            e = g[c:d, a:b].astype(np.float32)
            self.eye_thr.append(0.5 * (np.percentile(e, 10) + np.percentile(e, 70)))
        self.ref_open = self.openness(g, 0, 0)
        self.ref_sharp = self.sharp(g, 0, 0)

    def align(self, g):
        x0, x1, y0, y1 = self.reg.face
        (dx, dy), _ = cv2.phaseCorrelate(self.ref_face, g[y0:y1, x0:x1].astype(np.float32), self.win)
        lim = 0.25 * self.reg.fw
        return float(np.clip(dx, -lim, lim)), float(np.clip(dy, -lim, lim))

    @staticmethod
    def _crop(g, box, dx, dy):
        a, b, c, d = box
        dx, dy = int(round(dx)), int(round(dy))
        a, b = max(0, a + dx), min(g.shape[1], b + dx)
        c, d = max(0, c + dy), min(g.shape[0], d + dy)
        return g[c:d, a:b]

    def openness(self, g, dx, dy):
        return float(np.mean([(self._crop(g, box, dx, dy) < t).mean() for box, t in zip(self.reg.eyes, self.eye_thr)]))

    def sharp(self, g, dx, dy):
        return float(cv2.Laplacian(self._crop(g, self.reg.face, dx, dy), cv2.CV_32F).var())

    def mouth(self, g, dx, dy):
        a, b, c, d = self.reg.mouth
        dx, dy = int(round(dx)), int(round(dy))
        return g[max(0, c + dy):d + dy, max(0, a + dx):b + dx].astype(np.float32)

    def measure(self, frames):
        """frames: uint8 [F,H,W,3] -> dict of per-frame arrays."""
        op, sh, mo, off = [], [], [], []
        prev = None
        for f in frames:
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            dx, dy = self.align(g)
            off.append((dx, dy))
            op.append(self.openness(g, dx, dy) / max(self.ref_open, 1e-3))
            sh.append(self.sharp(g, dx, dy) / max(self.ref_sharp, 1e-3))
            m = self.mouth(g, dx, dy)
            if prev is not None and prev.shape == m.shape:
                mo.append(float(np.abs(m - prev).mean()))
            prev = m
        return dict(open=np.array(op), sharp=np.array(sh), mouth=np.array(mo if mo else [0.0]), off=np.array(off))


def pose_schedule(n_frames, rng, amp):
    """Periodic schedule of head poses (angle deg, dx, dy, scale-1) per frame: hold still for a few
    seconds, shift to a new pose over ~1 s, ...; starts and ends at the neutral pose."""
    A = np.array([1.6, 4.0, 2.5, 0.012]) * amp
    keys = [(0, np.zeros(4))]
    t = int(rng.uniform(1.5, 3.0) * FPS)
    while t < n_frames - 4 * FPS:
        v = rng.uniform(-1, 1, 4) * A
        if rng.random() < 0.3:
            v *= 0.25                       # near-neutral "settle back"
        keys.append((t, v))
        t += int(rng.uniform(2.5, 5.5) * FPS)
    keys.append((n_frames, np.zeros(4)))
    out = np.zeros((n_frames, 4))
    for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
        move = min(t1 - t0, int(rng.uniform(0.8, 1.5) * FPS))
        hold = t1 - t0 - move               # hold v0, then ease to v1
        for k in range(t1 - t0):
            s = 0.0 if k < hold else (k - hold + 1) / move
            s = s * s * (3 - 2 * s)
            out[t0 + k] = v0 + (v1 - v0) * s
    return out


def warp_head(rgb, reg, pose):
    ang, dx, dy, sc = pose
    Mx = cv2.getRotationMatrix2D(reg.pivot, float(ang), 1.0 + float(sc))
    Mx[:, 2] += (dx, dy)
    w = cv2.warpAffine(rgb, Mx, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    return (w * reg.mask + rgb * (1 - reg.mask)).round().clip(0, 255).astype(np.uint8)


_DIS = None


def morph(a, b, alpha, dis=None):
    """Flow-compensated cross-fade between two similar frames (no double image for small pose offsets)."""
    global _DIS
    if dis is None:
        if _DIS is None:
            _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis = _DIS
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    f = dis.calc(ga, gb, None)                        # a(p) ~ b(p + f(p))
    gy, gx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    wa = cv2.remap(a, gx - alpha * f[..., 0], gy - alpha * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, gx + (1 - alpha) * f[..., 0], gy + (1 - alpha) * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return blend(wa, wb, alpha)


class IdleBuilder:
    """Generates a long seamless idle loop for the loaded character (runs on the generation thread)."""

    def __init__(self, engine, ref_rgb, reg, seed, seconds=None, cands=None, sway=None, blinks=True):
        self.e, self.ref, self.reg = engine, ref_rgb, reg
        self.seed = seed
        self.seconds = IDLE_SECONDS if seconds is None else seconds
        self.cands = IDLE_CANDS if cands is None else cands
        self.sway = IDLE_SWAY if sway is None else sway
        self.blinks = blinks
        self.y0 = None                       # neutral reference latent (None: the character's own)
        self.probe = FrameProbe(ref_rgb, reg)
        self.rng = np.random.default_rng(seed)
        t = engine.torch
        self.eye_mask = t.ones(1, 5, H // 32, W // 32, device=engine.p.device, dtype=engine.p.param_dtype)
        y0, y1, x0, x1 = reg.eye_latent_cells()
        self.eye_mask[:, 2:, y0:y1, x0:x1] = IDLE_BLINK_BOOST

    def y_for(self, pose=None, rgb=None):
        torch, p = self.e.torch, self.e.p
        if rgb is None:
            if not np.any(pose):
                return self.e.y[5] if self.y0 is None else self.y0
            rgb = warp_head(self.ref, self.reg, pose)
        t = torch.from_numpy(rgb).to(p.device).permute(2, 0, 1)[None, :, None].to(p.param_dtype) / 127.5 - 1.0
        with torch.no_grad():
            # a still video encodes to identical latents after the first one, so 9 frames (2 latents,
            # the motion-encode shape that is compiled anyway) give the same y as upstream's 33
            lat = p.vae.encode(t.repeat(1, 1, MOTION_FRAMES, 1, 1))
        return torch.cat([lat[:, :1], lat[:, 1:2].expand(-1, 4, -1, -1)], 1).unsqueeze(0).contiguous()

    def generate(self, emb, motion, y, seed, boost):
        torch, p, e = self.e.torch, self.e.p, self.e
        g = p.generator
        g.manual_seed(int(seed))
        with torch.no_grad():
            m = motion.shape[1]
            x = torch.randn(p.config.out_dim, 5, p.lat_h, p.lat_w, dtype=p.param_dtype, device=p.device, generator=g)
            for i in range(len(p.timesteps) - 1):
                x[:, :m] = motion
                flow = p.model(x=x.unsqueeze(0), timestep=p.timesteps[i], context=emb, y=y)[0]
                x0 = x - flow * e.t_cur[i]
                t1 = e.t_cur[i + 1]
                nz = torch.randn(x0.size(), dtype=x0.dtype, device=p.device, generator=g)
                if boost and i < 2:
                    nz = nz * self.eye_mask
                x = (1 - t1) * x0 + t1 * nz
            x[:, :m] = motion
            video = p.vae.decode(x)
            if COLOR_CORR > 0:
                video = e.color_match(video, p.original_color_reference, COLOR_CORR)
            frames = ((video[0].float() + 1) * 127.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0)
        return video, frames

    @staticmethod
    def blink_of(op, prev):
        """Find a blink in a chunk's eye-openness curve (prev: openness of the preceding frames).
        A blink is a short dip (<= 6 frames) of >= 0.15 below the local level that recovers inside
        the chunk.  Returns (has_dip, ok); ok=False for long closures / a dip running into the end."""
        x = np.concatenate([prev, op])
        n0 = len(prev)
        lvl = np.array([np.percentile(x[max(0, k - 8):k + 9], 80) for k in range(len(x))])
        dip = lvl - x
        below = dip > 0.08
        deep = dip > 0.15
        runs, k = [], n0
        while k < len(x):
            if below[k]:
                j = k
                while j < len(x) and below[j]:
                    j += 1
                if deep[k:j].any():
                    runs.append((k, j))
                k = j
            else:
                k += 1
        if not runs:
            return False, True
        ok = len(runs) == 1 and runs[0][1] - runs[0][0] <= 6 and runs[0][1] < len(x) - 1 and x.min() > 0.25
        return True, ok

    def expected_offset(self, pose):
        """Where the pose warp moves the face centre (px), comparable with FrameProbe offsets."""
        ang, dx, dy, sc = pose
        Mx = cv2.getRotationMatrix2D(self.reg.pivot, float(ang), 1.0 + float(sc))
        Mx[:, 2] += (dx, dy)
        x0, x1, y0, y1 = self.reg.face
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
        return Mx @ c - c[:2]

    def build(self, audio_noise=0.0, log=print):
        e = self.e
        n_chunks = max(6, int(math.ceil((self.seconds + 2.0) * FPS / 24)))
        n_frames = n_chunks * 24
        poses = pose_schedule(n_frames + 48, self.rng, self.sway)
        win = int(AUDIO_CTX_S * SR)
        a = (self.rng.standard_normal(win).astype(np.float32) * audio_noise)
        emb = e.audio_embedding(a, 33, 0)
        y_ref = e.y[5] if self.y0 is None else self.y0
        motion = e.initial_motion() if self.y0 is None else self.y0[0][:, :1].clone()
        for k in range(2):                       # start-up transient from the still reference image
            v, _ = self.generate(emb, motion, y_ref, self.seed + 7919 * (k + 1), False)
            motion = e.motion_from(v, 33)
        frames, meta, opens, offs = [], [], [], []
        J0 = 24                                  # loop starts near this frame (chosen below)
        mouth_all, sharp_all, n_gen = [], [], 0
        prev_open = np.ones(8)
        last_blink = -int(1.0 * FPS)
        next_gap = self.rng.uniform(IDLE_BLINK_MIN, IDLE_BLINK_MAX) * FPS
        guard = int(1.0 * FPS)                   # no blink this close to the loop ends (cross-fade)
        tol = 0.03 * self.reg.fw                 # head may wander this far from the steered pose for free
        for c in range(n_chunks + 1):            # +1: tail used for the loop cross-fade
            f0 = c * 24
            pose = poses[min(f0 + 23, len(poses) - 1)]
            if c >= n_chunks - 1:
                # steer the end of the loop towards an early frame that already looks alike (used
                # as the reference image), the loop will start there
                if c == n_chunks - 1:
                    tl = thumb(frames[-1])
                    J0 = min(range(16, min(4 * FPS, len(frames) - 24)), key=lambda j: float(
                        ((thumb(frames[j]) - tl) ** 2).mean() + 400.0 * abs(opens[j] - opens[-1])))
                y = self.y_for(rgb=frames[J0])
                exp_off = offs[J0]
            else:
                y = self.y_for(pose)
                exp_off = self.expected_offset(pose)
            since = f0 - last_blink
            due = self.blinks and since >= next_gap and guard <= f0 and f0 + 24 <= n_frames - guard
            too_soon = self.blinks and (since < IDLE_BLINK_MIN * FPS * 0.75 or f0 < guard or f0 + 24 > n_frames - guard)
            homing = 2.0 if c >= n_chunks - 2 else 1.0
            n_try = IDLE_BLINK_CANDS if due else self.cands
            cands = []
            for j in range(n_try):
                boost = due and IDLE_BLINK_BOOST != 1.0 and j >= 2
                seed = self.seed * 100003 + c * 101 + j
                v, fr = self.generate(emb, motion, y, seed, boost)
                n_gen += 1
                new = fr[MOTION_FRAMES:].cpu().numpy()
                ms = self.probe.measure(new)
                blink, ok = self.blink_of(ms["open"], prev_open)
                mmot, shp = float(ms["mouth"].mean()), float(ms["sharp"].mean())
                mouth_all.append(mmot)
                sharp_all.append(shp)
                perr = float(np.hypot(*(ms["off"][-6:].mean(0) - exp_off)))
                cands.append(dict(v=v.cpu(), new=new, ms=ms, blink=blink, ok=ok, mmot=mmot, shp=shp, perr=perr,
                                  seed=seed, boost=boost))
                ref_m = float(np.median(mouth_all))
                if due and blink and ok and mmot <= 1.3 * ref_m and perr < 2 * tol:
                    break
                if not due and j + 1 >= self.cands:
                    break
            ref_m, ref_s = float(np.median(mouth_all)), float(np.median(sharp_all))
            for d in cands:
                cost = d["mmot"] / max(ref_m, 1e-3) + 5.0 * max(0.0, 0.95 * ref_s - d["shp"]) / max(ref_s, 1e-3)
                cost += 0.5 * homing * max(0.0, d["perr"] - tol) / tol
                if d["mmot"] > 1.8 * ref_m:
                    cost += 5
                if d["blink"] and not d["ok"]:
                    cost += 10
                if due:
                    cost += 0.0 if (d["blink"] and d["ok"]) else 2.0
                elif d["blink"] and too_soon:
                    cost += 5
                d["cost"] = cost
            d = min(cands, key=lambda d: d["cost"])
            blink = d["blink"] and d["ok"]
            prev_open = d["ms"]["open"][-8:]
            if blink:
                last_blink = f0 + int(np.argmin(d["ms"]["open"]))
                next_gap = self.rng.uniform(IDLE_BLINK_MIN, IDLE_BLINK_MAX) * FPS
            motion = e.motion_from(d["v"].to(e.p.device), 33)
            n_c = len(cands)
            del cands
            frames.extend(list(d["new"]))
            opens.extend(list(d["ms"]["open"]))
            offs.extend(list(d["ms"]["off"]))
            meta.append(dict(chunk=c, n=n_c, boost=bool(d["boost"]), blink=bool(blink), cost=round(float(d["cost"]), 2),
                             mouth=round(float(d["mmot"]), 2), sharp=round(float(d["shp"]), 2), perr=round(float(d["perr"]), 1), due=bool(due)))
        loop = self.close_loop(frames, n_frames, np.array(opens), J0)
        log(f"idle: {n_chunks} chunks, {n_gen} generations, {sum(m['blink'] for m in meta)} blinks, loop {len(loop)} frames")
        return loop, meta

    def close_loop(self, frames, n_frames, opens, j0, F=12):
        """frames: n_frames + 24 generated frames.  The last F frames of the loop are cross-faded
        into the F frames that precede the loop start, so playback wraps without a jump; start and
        end are chosen where the two ends look most alike (whole frame and eye openness)."""
        th = np.stack([thumb(f) for f in frames])
        best = None
        for j in range(max(F, j0 - 12), j0 + 13):            # loop start
            for i in range(n_frames - 24, len(frames) - 1):  # loop end (exclusive)
                d = float(np.mean([((th[i - F + k] - th[j - F + k]) ** 2).mean() for k in range(0, F, 2)]))
                d += 400.0 * float(np.abs(opens[i - F:i] - opens[j - F:j]).max())
                if best is None or d < best[0]:
                    best = (d, i, j)
        _, i, j = best
        loop = list(frames[j:i])
        for k in range(F):                        # loop[-F+k] blends into frames[j-F+k]
            a = (k + 1) / (F + 1)
            loop[len(loop) - F + k] = morph(frames[i - F + k], frames[j - F + k], a)
        self.seam = (j, i, best[0])
        return loop


# ----------------------------------------------------------------------------- busy pose
# "Looking down at the desk" with a single reference image.  The model reproduces whatever the
# reference latent y shows (head pose AND eyelids), so the busy reference is built from the
# character's own picture: (1) the eye regions are replaced by those of the most closed blink frame
# of the normal idle loop (lowered lids; without this the pitched head keeps staring at the camera
# from under the brows), (2) the head region is warped like a head pitched down, turned and tilted a
# little (pseudo-3D: displacement proportional to a paraboloid "depth" of the head, so the features
# slide down inside the head outline and the outline stays put).  Everything except the small eye
# patches comes from the original pixels, so the busy loop is as sharp as the normal one.  With that
# y the eyes stay lowered (no blinks to schedule) and speech keeps its lip motion.
BUSY = os.environ.get("FH_BUSY", "1") == "1"
BUSY_POSE = tuple(float(x) for x in os.environ.get("FH_BUSY_POSE", "14,8,0.08,3").split(","))  # pitch, yaw, drop/face height, roll
BUSY_SECONDS = float(os.environ.get("FH_BUSY_SECONDS", "14"))        # busy loop length
BUSY_CANDS = int(os.environ.get("FH_BUSY_CANDIDATES", "2"))          # seeds tried per chunk
BUSY_SWAY = float(os.environ.get("FH_BUSY_SWAY", "1.0"))
BUSY_MAX_OPEN = float(os.environ.get("FH_BUSY_MAX_OPEN", "0.75"))    # no blink frame at least this closed -> no busy pose
POSE_LEAD = int(os.environ.get("FH_POSE_LEAD_FRAMES", "14"))         # idle frames played while a pose transition is computed
POSE_FRAMES = int(os.environ.get("FH_POSE_FRAMES", "26"))            # length of a pose transition


def look_field(reg, pitch, yaw, drop, roll, depth=0.6):
    """Displacement field (dx, dy) of the head for a pseudo-3D rotation, zero outside the head."""
    fw, fh = reg.fw, reg.fh
    cx, cy = reg.pivot[0], reg.pivot[1] - fh
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - cx) / (0.85 * fw)) ** 2 + ((yy - cy) / (1.1 * fh)) ** 2
    inside = np.clip(1 - r2, 0, 1)
    z = depth * fw * inside
    soft = np.sqrt(inside)
    p, q, a = np.deg2rad(pitch), np.deg2rad(yaw), np.deg2rad(roll)
    dy = z * np.sin(p) - (yy - cy) * (1 - np.cos(p)) * soft + drop * fh * soft
    dx = z * np.sin(q)
    ux, uy = xx - reg.pivot[0], yy - reg.pivot[1]
    dx = dx + (np.cos(a) * ux - np.sin(a) * uy - ux) * soft
    dy = dy + (np.sin(a) * ux + np.cos(a) * uy - uy) * soft
    return dx.astype(np.float32), dy.astype(np.float32)


def backward_field(field):
    """Backward displacement (bx, by) of a forward field: warped(p) = image(p + b(p))."""
    dx, dy = field
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx, sy = xx - dx, yy - dy
    for _ in range(4):                      # fixed-point iteration: src = p - d(src)
        sx, sy = xx - cv2.remap(dx, sx, sy, cv2.INTER_LINEAR), yy - cv2.remap(dy, sx, sy, cv2.INTER_LINEAR)
    return sx - xx, sy - yy


_GRID = None


def shift_image(rgb, disp, g=1.0, interp=cv2.INTER_LANCZOS4):
    """out(p) = rgb(p + g * disp(p))"""
    global _GRID
    if _GRID is None:
        _GRID = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(rgb, _GRID[1] + g * disp[0], _GRID[0] + g * disp[1], interp, borderMode=cv2.BORDER_REFLECT)


def warp_look(rgb, field):
    return shift_image(rgb, backward_field(field))


def move_points(pts, field):
    dx, dy = field
    out = []
    for x, y in pts:
        xi, yi = int(np.clip(round(x), 0, W - 1)), int(np.clip(round(y), 0, H - 1))
        out.append([round(x + float(dx[yi, xi]), 1), round(y + float(dy[yi, xi]), 1)])
    return out


def closed_eye_reference(ref, reg, idle):
    """The reference image with the eye regions of the most closed (and sharpest, best aligned)
    blink frame of the idle loop pasted in.  Returns (image, info) or (None, info)."""
    probe = FrameProbe(ref, reg)
    op = np.empty(idle.n)
    for i in range(idle.n):
        op[i] = probe.openness(cv2.cvtColor(idle.frame(i), cv2.COLOR_RGB2GRAY), 0, 0)
    op /= max(probe.ref_open, 1e-3)
    best = None
    for i in np.argsort(op)[:30]:
        f = idle.frame(int(i))
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        dx, dy = probe.align(g)
        o = probe.openness(g, dx, dy) / max(probe.ref_open, 1e-3)
        shp = probe.sharp(g, dx, dy) / max(probe.ref_sharp, 1e-3)
        cost = 10.0 * o + 0.25 * float(np.hypot(dx, dy)) - 4.0 * shp
        if best is None or cost < best[0]:
            best = (cost, int(i), f, dx, dy, o, shp)
    _, i, f, dx, dy, o, shp = best
    info = dict(frame=i, open=round(o, 2), off=[round(dx, 1), round(dy, 1)], sharp=round(shp, 2),
                curve=[round(float(v), 2) for v in op])
    if o > BUSY_MAX_OPEN:
        return None, info
    e = cv2.warpAffine(f, np.float32([[1, 0, -dx], [0, 1, -dy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = np.zeros((H, W), np.float32)
    for (a, b, c, d) in reg.eyes:
        ew = b - a
        cv2.ellipse(m, ((a + b) // 2, int((c + d) / 2 - 0.02 * ew)), (int(0.8 * ew), int(0.5 * (d - c) + 0.375 * ew)), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.12 * (reg.eyes[0][1] - reg.eyes[0][0])))[..., None]
    return (e * m + ref * (1 - m)).round().clip(0, 255).astype(np.uint8), info


# ----------------------------------------------------------------------------- worker
class Turn:
    def __init__(self, tid, epoch):
        self.id, self.epoch = tid, epoch
        self.audio = np.zeros(0, np.float32)
        self.final = False
        self.n_gen = 0               # frames generated (and handed to the sender)
        self.n_chunks = 0
        self.motion = None
        self.pose = None             # pose the turn is generated in (the one on screen when it started)
        self.t_first_audio = time.monotonic()


class AvatarWorker:
    def __init__(self):
        self.q = queue.Queue()
        self.sendq = queue.Queue()
        self.conn = None
        self.epoch = 0                      # bumped on flush (from the event-loop thread)
        self.engine = None
        self.idle = None
        self.loaded = False
        self.loaded_key = None
        self.lock = threading.Lock()        # guards idle-emission state below
        self.idle_pos = 0
        self.idle_prefix = []               # JPEGs to play before the loop continues
        self.speaking = False               # speech frames have been sent for the active turn
        self.resume_at = 0.0                # monotonic time idle may resume
        self.turn_t_first_frame = None
        self.turn_sent = {}                 # idx -> jpeg of the current/last turn (for flush fade)
        self.pose = ""                      # wanted pose ("" | "busy"); generation thread only
        self.loops = {}                     # pose name -> Idle (self.idle is the one being shown)
        self.ysets = {}                     # pose name -> {n_lat: reference latent}
        self.switch = None                  # generated pose transition waiting for its loop position
        self.trans = None                   # the transition whose frames are in idle_prefix right now
        self.pose_lead = POSE_LEAD
        self.turn_pose = None               # pose of the current/last turn
        self.pose_tools = None              # warp fields etc. for pose transitions of the loaded character
        threading.Thread(target=self._gen_loop, name="flashhead-gen", daemon=True).start()
        threading.Thread(target=self._send_loop, name="flashhead-send", daemon=True).start()
        threading.Thread(target=self._idle_loop, name="flashhead-idle", daemon=True).start()
        if BUSY:
            threading.Thread(target=self._pose_loop, name="flashhead-pose", daemon=True).start()

    # ---------------- event-loop side (must be quick)
    def on_connect(self, conn):
        self.conn = conn
        if self.loaded:
            conn.send({"ev": "ready", "fps": FPS, "w": W, "h": H})

    def on_disconnect(self, conn):
        if self.conn is conn:
            self.conn = None
            self.epoch += 1
            self.q.put(("flush", self.epoch, None, None))

    def on_message(self, conn, h, payload):
        op = h.get("op")
        if op == "audio":
            self.q.put(("audio", self.epoch, h, payload))
        elif op == "flush":
            self.epoch += 1
            self.q.put(("flush", self.epoch, None, None))
        elif op == "load":
            self.q.put(("load", self.epoch, h, None))
        elif op == "pose":
            self.q.put(("pose", self.epoch, h, None))
        # "listen" and unknown ops are ignored

    def send(self, h, payload=b""):
        c = self.conn
        if c is not None:
            c.send(h, payload)

    # ---------------- generation thread
    def _gen_loop(self):
        try:
            self.engine = Engine()
            char = DEFAULT_CHARACTER or next((os.path.join("/opt/tutor/characters", f) for f in
                                             ("default.png", "default.jpg", "default.jpeg")
                                             if os.path.exists(os.path.join("/opt/tutor/characters", f))), "")
            if char:
                self._load(char)
        except Exception as e:
            traceback.print_exc()
            self.send({"ev": "error", "msg": f"flashhead init failed: {e}"})
        turn = None
        pending_bridge = None
        while True:
            busy = turn is not None and self._chunk_ready(turn)
            try:
                item = self.q.get_nowait() if (busy or pending_bridge is not None) else self.q.get(timeout=0.05)
            except queue.Empty:
                item = None
            if item is not None:
                kind, ep, h, payload = item
                try:
                    if kind == "flush":
                        self._after_flush()
                        turn = pending_bridge = None
                    elif kind == "load":
                        turn = pending_bridge = None
                        self._load(h.get("character", ""))
                    elif kind == "pose":
                        name = h.get("name") or ""
                        if name in self.loops and name != self.pose:      # unknown / unavailable pose: no-op
                            self.pose = name
                            log(f"pose -> {name or 'normal'}")
                    elif kind == "audio" and ep == self.epoch:
                        if not self.loaded:
                            raise RuntimeError("no character loaded")
                        tid = h.get("id")
                        if turn is None or turn.id != tid:
                            turn = self._start_turn(tid)
                            pending_bridge = None
                        pcm = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
                        if len(pcm):
                            turn.audio = np.concatenate([turn.audio, pcm])
                        if h.get("final"):
                            turn.final = True
                except Exception as e:
                    traceback.print_exc()
                    self.send({"ev": "error", "msg": str(e)})
                continue                # drain everything queued before generating
            if turn is None:
                if pending_bridge is not None:
                    pending_bridge = self._run_bridge(pending_bridge)
                continue
            if turn.epoch != self.epoch:
                turn = None
                continue
            try:
                if self._chunk_ready(turn):
                    self._gen_chunk(turn)
                if turn.final and turn.n_gen >= self._total_frames(turn) and turn.epoch == self.epoch:
                    self.sendq.put(("done", turn.epoch, turn.id, None))
                    log(f"turn {turn.id}: done, {turn.n_gen} frames for {len(turn.audio) / SR:.2f}s audio")
                    if BRIDGE:
                        pending_bridge = turn
                    else:
                        self._schedule_resume(turn, None)
                    turn = None
            except Exception as e:
                traceback.print_exc()
                self.send({"ev": "error", "msg": f"generation failed: {e}"})
                turn = None

    def _total_frames(self, turn):
        return math.ceil(len(turn.audio) / SPF)

    def _chunk_ready(self, turn):
        if not self.loaded or turn.epoch != self.epoch:
            return False
        if turn.final:
            return turn.n_gen < self._total_frames(turn)
        avail = len(turn.audio) // SPF - LOOKAHEAD - turn.n_gen
        i = turn.n_chunks
        if i == 0:
            need = FIRST_MIN
        elif i < len(RAMP):
            need = RAMP[i - 1]          # ramp chunks may run with a partial tail (emit what has audio)
        else:
            need = CHUNK
        return avail >= min(need, self._target(turn))

    def _target(self, turn):
        return RAMP[turn.n_chunks] if turn.n_chunks < len(RAMP) else CHUNK

    def _start_turn(self, tid):
        turn = Turn(tid, self.epoch)
        with self.lock:
            self.speaking = False           # idle keeps running until the first speech frame
            if self.trans is None:          # (a pose transition keeps playing)
                self.idle_prefix = []
            self.resume_at = float("inf")
            self.turn_t_first_frame = None
            self.turn_sent = {}
        return turn

    def _gen_chunk(self, turn):
        e = self.engine
        # c: frames generated (multiple of 8, model granularity); k: frames emitted (<= c).  When k < c
        # the tail is padded with silence and the next chunk continues from frame k (motion is
        # re-encoded from the 9 frames ending there), so the first chunk can start early.
        c = self._target(turn)
        if turn.final:
            k = self._total_frames(turn) - turn.n_gen
            c = min(c, max(8, 8 * math.ceil(k / 8)))     # don't generate far past the end
        else:
            k = len(turn.audio) // SPF - LOOKAHEAD - turn.n_gen
        k = min(k, c)
        n_lat = 2 + c // 8
        f = MOTION_FRAMES + c
        end = (turn.n_gen + c + LOOKAHEAD) * SPF
        win = int(AUDIO_CTX_S * SR)
        need = end - len(turn.audio)
        audio = turn.audio if need <= 0 else np.concatenate([turn.audio, np.zeros(need, np.float32)])
        seg = audio[max(0, end - win):end]
        if len(seg) < win:
            seg = np.concatenate([np.zeros(win - len(seg), np.float32), seg])
        t0 = time.monotonic()
        if turn.motion is None:         # continue from the idle frame that is on screen right now
            turn.motion, turn.pose = self._onscreen_motion()
            self.turn_pose = turn.pose
        emb = e.audio_embedding(seg, f, LOOKAHEAD)
        ep = turn.epoch
        video, frames = e.generate(emb, n_lat, turn.motion, abort=lambda: self.epoch != ep, y=self.ysets[turn.pose][n_lat])
        if video is None:
            return
        new = frames[MOTION_FRAMES:MOTION_FRAMES + k].cpu().numpy()
        self.sendq.put(("frames", ep, turn.id, (turn.n_gen, new)))      # send before the motion encode
        dt = time.monotonic() - t0
        turn.motion = e.motion_from(video, MOTION_FRAMES + k)
        log(f"turn {turn.id}: chunk {c} frames (sent {k}) idx {turn.n_gen}.. gen {dt * 1000:.0f} ms, "
            f"audio buffered {len(turn.audio) / SR:.2f}s, since first audio {time.monotonic() - turn.t_first_audio:.3f}s")
        turn.n_gen += k
        turn.n_chunks += 1

    def _set_idle(self, idle, pos, prefix):
        """Replace what the idle thread plays next (call with self.lock held)."""
        self.idle, self.idle_pos, self.idle_prefix = idle, pos % idle.n, prefix
        self.switch = self.trans = None

    def _schedule_resume(self, turn, prefix_and_pos, idle=None):
        """Idle resumes when the turn would have finished playing."""
        n = self._total_frames(turn)
        snap = None
        with self.lock:
            t_first = self.turn_t_first_frame or time.monotonic()
            self.resume_at = t_first + n / FPS
            if prefix_and_pos is not None:
                self._set_idle(idle or self.idle, prefix_and_pos[1], prefix_and_pos[0])
            elif turn.pose is not None and self.idle is not None and turn.pose != self.idle.name and self.turn_sent:
                snap = self.turn_sent[max(self.turn_sent)]     # no bridge and the turn ended in the other pose
            elif self.trans is not None:    # the rest of a pose transition the turn interrupted is stale
                self.idle_prefix, self.trans = [], None
        if snap is not None:
            tgt = self.loops[turn.pose]
            j = tgt.nearest(cv2.cvtColor(cv2.imdecode(np.frombuffer(snap, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
            with self.lock:
                self._set_idle(tgt, j + 1, [])

    def _onscreen_motion(self):
        """(motion latent, pose name) of the idle frame that is on screen, also in the middle of a
        pose transition (then the pose is the one the picture is closer to)."""
        with self.lock:
            idle, pos, tr = self.idle, self.idle_pos, self.trans
            k = tr["n"] - len(self.idle_prefix) if tr is not None and self.idle_prefix else None
        if k is None:
            return idle.motion[(pos - 1) % idle.n], idle.name
        old, s = tr["old"], tr["s"]
        pose = old.name if 2 * k < tr["n"] else tr["target"].name
        if k == 0:
            return old.motion[(s - 1) % old.n], pose
        fr = [old.frame(s - 9 + k + i) for i in range(9 - k)] + tr["rgb"][max(0, k - 9):k]
        return self.engine.encode_motion(fr), pose

    # ---------------- pose thread (CPU only)
    def _pose_loop(self):
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        while True:
            time.sleep(0.04)
            try:
                self._pose_step()
            except Exception:
                traceback.print_exc()
                time.sleep(1.0)

    def _pose_step(self):
        """While idle: if the loop on screen is not the wanted pose, compute a transition that starts
        at the idle frame which will be on screen ~POSE_LEAD frames from now and hand it to the idle
        thread.  Looking down: the normal loop keeps playing while its head is warped towards the
        busy pose (fraction g: 0 -> 1) and the picture is flow-morphed into the busy loop (weight a,
        second half: the lids go down).  Looking up is the same played the other way round."""
        want = self.pose
        with self.lock:
            idle, loops, tools = self.idle, self.loops, self.pose_tools
            if self.switch is not None and self.switch["target"].name != want:
                self.switch = None          # the pose was changed back before the transition started
            if idle is None or idle.name == want or self.switch is not None or self.idle_prefix or self.speaking:
                return
            pos0 = self.idle_pos
        target = loops.get(want)
        if target is None or tools is None or loops.get(idle.name) is not idle:
            return
        if self.conn is None:               # nobody is watching
            with self.lock:
                if self.idle is idle:
                    self._set_idle(target, 0, [])
            return
        t0 = time.monotonic()
        K, lead = POSE_FRAMES, self.pose_lead
        normal, busy, back, fwd, clean = loops[""], loops["busy"], tools["back"], tools["fwd"], tools["clean"]
        ease = lambda u: u * u * (3 - 2 * u)
        if want == "busy":
            s = n0 = (pos0 + lead) % normal.n
            b0 = busy.nearest(shift_image(normal.frame(n0 + K - 1), back, 1.0, cv2.INTER_LINEAR)) - (K - 1)
            pos = b0 + K
        else:
            s = b0 = (pos0 + lead) % busy.n
            t = thumb(shift_image(busy.frame(b0), fwd, 1.0, cv2.INTER_LINEAR))     # ~ this busy frame with the head up
            d = ((normal.thumbs - t[None]) ** 2).mean(axis=(1, 2))
            n0 = int(np.argmin(np.where(clean, d, np.inf) if clean.any() else d))
            pos = n0 + K
        rgb = []
        for k in range(K):
            u = (k + 1) / (K + 1)
            if want == "busy":
                g, a = ease(u), ease(max(0.0, (u - 0.35) / 0.65))
            else:
                g, a = 1 - ease(u), 1 - ease(min(1.0, u / 0.65))
            w = shift_image(normal.frame(n0 + k), back, g, cv2.INTER_CUBIC) if a < 1 else None
            rgb.append(busy.frame(b0 + k) if a >= 1 else w if a <= 0 else morph(w, busy.frame(b0 + k), a, self._dis))
        sw = dict(old=idle, s=s, rgb=rgb, jpg=[jpeg(f) for f in rgb], n=K, target=target, pos=pos % target.n)
        with self.lock:
            left = (s - self.idle_pos) % idle.n
            ok = self.idle is idle and not self.idle_prefix and not self.speaking and left <= lead
            if ok:
                self.switch = sw
        dt = time.monotonic() - t0
        if ok:
            self.pose_lead = POSE_LEAD
            log(f"pose transition to {want or 'normal'}: computed in {dt * 1000:.0f} ms, starts in {left} frames")
        elif left > lead:                   # too slow (CPU busy): try again with more lead
            self.pose_lead = min(lead + 10, 75)
            log(f"pose transition to {want or 'normal'} took {dt * 1000:.0f} ms, retrying with lead {self.pose_lead}")

    def _run_bridge(self, turn):
        """Silent continuation after the turn, cross-faded into the idle loop."""
        if turn.motion is None:
            self._schedule_resume(turn, None)
            return None
        try:
            e = self.engine
            c = 16
            end = (turn.n_gen + c) * SPF
            win = int(AUDIO_CTX_S * SR)
            audio = np.concatenate([turn.audio[:turn.n_gen * SPF], np.zeros(end - turn.n_gen * SPF, np.float32)])
            seg = audio[max(0, end - win):end]
            if len(seg) < win:
                seg = np.concatenate([np.zeros(win - len(seg), np.float32), seg])
            emb = e.audio_embedding(seg, MOTION_FRAMES + c, 0)
            ep = self.epoch
            pose = turn.pose or ""          # bridge in the pose the turn ended in; _pose_step does the rest
            idle = self.loops.get(pose) or self.idle
            _v, frames = e.generate(emb, 2 + c // 8, turn.motion, abort=lambda: self.epoch != ep or not self.q.empty(),
                                    y=self.ysets[idle.name][2 + c // 8])
            if frames is None or self.epoch != ep or not self.q.empty():
                # a new turn arrived; still schedule the resume so idle is not stuck
                self._schedule_resume(turn, None)
                return None
            b = frames[MOTION_FRAMES:].cpu().numpy()
            keep = c - FADE
            j = idle.nearest(b[keep])
            out = [b[k] for k in range(keep)]
            for k in range(FADE):
                out.append(blend(b[keep + k], idle.frame(j + 1 + k), (k + 1) / FADE))
            self._schedule_resume(turn, ([jpeg(f) for f in out], (j + 1 + FADE) % idle.n), idle)
        except Exception:
            traceback.print_exc()
            self._schedule_resume(turn, None)
        return None

    def _after_flush(self):
        """Cross-fade from the frame that is (probably) on screen into the idle loop."""
        with self.lock:
            t_first, sent = self.turn_t_first_frame, self.turn_sent
            self.speaking = False
            self.resume_at = 0.0
            if sent or self.trans is None:  # (a pose transition that is playing in idle goes on)
                self.idle_prefix = []
                self.trans = None
            self.turn_t_first_frame = None
            self.turn_sent = {}
        if not sent or t_first is None or self.idle is None:
            return
        shown = min(max(sent), max(0, int((time.monotonic() - t_first) * FPS)))
        stale = (time.monotonic() - t_first) * FPS > max(sent) + 2 * FPS      # the turn finished playing long ago
        jpg = sent.get(shown) or sent[max(sent)]
        cur = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        # into the loop (pose) that looks most like the frame on screen; _pose_step moves on from there
        same = self.turn_pose in (None, self.idle.name)      # (always, unless a pose change crossed the turn)
        loops = [self.idle] if stale or same else list(set(self.loops.values()) | {self.idle})
        idle, (j, _) = min(((l, l.nearest_d(cur)) for l in loops), key=lambda t: t[1][1])
        pre = [jpeg(blend(cur, idle.frame(j + 1 + k), (k + 1) / 6)) for k in range(6)]
        with self.lock:
            self._set_idle(idle, j + 7, pre)

    def _legacy_idle(self):
        """Old idle: a few silent chunks from the reference image, ping-pong looped."""
        e = self.engine
        n_idle = (IDLE_CHUNKS + 1) * 24
        rng = np.random.default_rng(SEED)
        silent = (rng.standard_normal(int(AUDIO_CTX_S * SR) + n_idle * SPF).astype(np.float32) * IDLE_NOISE)
        motion = e.initial_motion()
        frames = []
        win = int(AUDIO_CTX_S * SR)
        for k in range(IDLE_CHUNKS + 1):
            end = win + (k + 1) * 24 * SPF
            emb = e.audio_embedding(silent[end - win:end], 33, 0)
            v, fr = e.generate(emb, 5, motion)
            motion = e.motion_from(v, 33)
            if k > 0:                                   # first chunk = start-up transient
                frames.extend(list(fr[MOTION_FRAMES:].cpu().numpy()))
        loop = frames + frames[-2:0:-1]                 # ping-pong, no duplicated end frames
        return Idle([jpeg(f) for f in loop], self._loop_motions(loop))

    def _loop_motions(self, loop, stride=1):
        """VAE motion latents for continuing after every loop position (9 frames ending there).
        With stride > 1 only every stride-th position is encoded and the others reuse the latent of
        the position before (a turn then continues from a state <= stride-1 frames old)."""
        e, n = self.engine, len(loop)
        out = []
        for i in range(n):
            out.append(e.encode_motion([loop[(i - 8 + k) % n] for k in range(9)]) if i % stride == 0 else out[-1])
        return out

    @staticmethod
    def _idle_key(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read())
        settings = dict(v=2, mode=IDLE_MODE, seconds=IDLE_SECONDS, cands=IDLE_CANDS, blink_cands=IDLE_BLINK_CANDS,
                        sway=IDLE_SWAY, boost=IDLE_BLINK_BOOST, blink=(IDLE_BLINK_MIN, IDLE_BLINK_MAX), noise=IDLE_NOISE,
                        seed=SEED, steps=STEPS, cc=COLOR_CORR, size=(H, W), jpeg=JPEG_Q, ckpt=os.path.basename(CKPT_DIR))
        h.update(_json.dumps(settings, sort_keys=True).encode())
        return h.hexdigest()[:24]

    def _ref_rgb(self):
        """The reference image exactly as the model sees it (resized / centre-cropped)."""
        r = self.engine.p.original_color_reference[0, :, 0]
        return ((r.float() + 1) * 127.5).round().clamp(0, 255).to(self.engine.torch.uint8).permute(1, 2, 0).cpu().numpy()

    def _idle_cached(self, cdir, name=""):
        torch = self.engine.torch
        if not cdir or not os.path.exists(os.path.join(cdir, "meta.json")):
            return None
        try:
            t0 = time.monotonic()
            meta = _json.load(open(os.path.join(cdir, "meta.json")))
            jpgs = []
            for i in range(meta["n"]):
                with open(os.path.join(cdir, "frames", f"{i:05d}.jpg"), "rb") as f:
                    jpgs.append(f.read())
            mot = torch.load(os.path.join(cdir, "motion.pt"), map_location=self.engine.p.device)
            idle = Idle(jpgs, list(mot.unbind(0)), name=name, landmarks=meta.get("landmarks"))
            log(f"{name or 'idle'} loop from cache {cdir} ({idle.n} frames, {time.monotonic() - t0:.1f}s)")
            return idle
        except Exception:
            traceback.print_exc()
            log("idle cache unreadable, regenerating")
            return None

    def _live_idle(self, path, ref, lm_proc, cdir):
        e = self.engine
        torch = e.torch
        t0 = time.monotonic()
        pts = finish_landmarks(lm_proc)
        try:
            os.remove(lm_proc.args[4])
        except Exception:
            pass
        if pts is None:
            log("idle: no face landmarks (using a centred-portrait guess)")
        reg = FaceRegions(pts)
        t_lm = time.monotonic() - t0
        builder = IdleBuilder(e, ref, reg, SEED)
        loop, meta = builder.build(audio_noise=IDLE_NOISE, log=log)
        t_gen = time.monotonic() - t0 - t_lm
        jpgs = [jpeg(f) for f in loop]
        motions = self._loop_motions(loop, IDLE_MOTION_STRIDE)
        log(f"idle: waited {t_lm:.1f}s for landmarks, generation {t_gen:.1f}s, "
            f"motion latents {time.monotonic() - t0 - t_lm - t_gen:.1f}s")
        if cdir:
            try:
                tmp = cdir + f".tmp{os.getpid()}"
                shutil.rmtree(tmp, ignore_errors=True)
                os.makedirs(os.path.join(tmp, "frames"))
                for i, j in enumerate(jpgs):
                    with open(os.path.join(tmp, "frames", f"{i:05d}.jpg"), "wb") as f:
                        f.write(j)
                torch.save(torch.stack(motions).cpu(), os.path.join(tmp, "motion.pt"))
                with open(os.path.join(tmp, "meta.json"), "w") as f:
                    _json.dump(dict(n=len(jpgs), image=os.path.realpath(path), landmarks=pts, chunks=meta,
                                    seam=[int(x) if i < 2 else float(x) for i, x in enumerate(getattr(builder, "seam", ()))],
                                    gen_s=round(time.monotonic() - t0, 1)), f)
                shutil.rmtree(cdir, ignore_errors=True)
                os.rename(tmp, cdir)
                log(f"idle: cached in {cdir}")
            except Exception:
                traceback.print_exc()
                log(f"idle: could not write cache {cdir}")
        return Idle(jpgs, motions, landmarks=pts)

    @staticmethod
    def _busy_settings():
        return dict(v=1, pose=BUSY_POSE, seconds=BUSY_SECONDS, cands=BUSY_CANDS, sway=BUSY_SWAY, max_open=BUSY_MAX_OPEN,
                    stride=IDLE_MOTION_STRIDE)

    def _busy_idle(self, path, ref, idle):
        """The "busy" loop (looking down at the desk) and its reference latent, from the cache or
        generated from the normal idle loop.  Returns (Idle, y) or (None, None)."""
        e = self.engine
        torch = e.torch
        if idle.landmarks is None:
            log("busy: no face landmarks, pose 'busy' not available")
            return None, None, None
        cdir = None
        if IDLE_CACHE:
            key = hashlib.sha256((self._idle_key(path) + _json.dumps(self._busy_settings(), sort_keys=True)).encode()).hexdigest()[:24]
            cdir = os.path.join(IDLE_CACHE, key)
        reg = FaceRegions(idle.landmarks)
        field = look_field(reg, *BUSY_POSE)
        back = backward_field(field)

        def tools(curve):
            # frames of the normal loop from which a pose transition may run (no blink during it)
            c = np.asarray(curve, np.float32)
            blink = c < 0.85 * float(np.median(c))
            clean = np.array([not any(blink[(i + k) % len(c)] for k in range(-3, POSE_FRAMES + 3)) for i in range(len(c))])
            return dict(back=back, fwd=field, clean=clean)

        builder = IdleBuilder(e, ref, reg, SEED + 1)     # (only for y_for here)
        ref_png = os.path.join(cdir, "ref.png") if cdir else None
        if ref_png and os.path.exists(ref_png):
            busy = self._idle_cached(cdir, "busy")
            if busy is not None:
                bref = cv2.cvtColor(cv2.imread(ref_png), cv2.COLOR_BGR2RGB)
                curve = _json.load(open(os.path.join(cdir, "meta.json"))).get("eyes", {}).get("curve", [])
                if len(curve) == idle.n:
                    return busy, builder.y_for(rgb=bref), tools(curve)
        t0 = time.monotonic()
        closed, info = closed_eye_reference(ref, reg, idle)
        if closed is None:
            info.pop("curve")
            log(f"busy: no closed-eye frame in the idle loop ({info}), pose 'busy' not available")
            return None, None, None
        bref = shift_image(closed, back)
        pts = move_points(idle.landmarks, field)
        t_ref = time.monotonic() - t0
        builder = IdleBuilder(e, bref, FaceRegions(pts), SEED + 1, seconds=BUSY_SECONDS, cands=BUSY_CANDS, sway=BUSY_SWAY, blinks=False)
        y = builder.y0 = builder.y_for(rgb=bref)
        loop, meta = builder.build(audio_noise=IDLE_NOISE, log=log)
        t_gen = time.monotonic() - t0 - t_ref
        jpgs = [jpeg(f) for f in loop]
        motions = self._loop_motions(loop, IDLE_MOTION_STRIDE)
        log(f"busy: reference {t_ref:.1f}s (eyes from idle frame {info['frame']}, openness {info['open']}), generation {t_gen:.1f}s, "
            f"motion latents {time.monotonic() - t0 - t_ref - t_gen:.1f}s")
        if cdir:
            try:
                tmp = cdir + f".tmp{os.getpid()}"
                shutil.rmtree(tmp, ignore_errors=True)
                os.makedirs(os.path.join(tmp, "frames"))
                for i, j in enumerate(jpgs):
                    with open(os.path.join(tmp, "frames", f"{i:05d}.jpg"), "wb") as f:
                        f.write(j)
                torch.save(torch.stack(motions).cpu(), os.path.join(tmp, "motion.pt"))
                cv2.imwrite(os.path.join(tmp, "ref.png"), cv2.cvtColor(bref, cv2.COLOR_RGB2BGR))
                with open(os.path.join(tmp, "meta.json"), "w") as f:
                    _json.dump(dict(n=len(jpgs), image=os.path.realpath(path), pose="busy", busy=self._busy_settings(), eyes=info,
                                    landmarks=pts, chunks=meta, gen_s=round(time.monotonic() - t0, 1)), f)
                shutil.rmtree(cdir, ignore_errors=True)
                os.rename(tmp, cdir)
                log(f"busy: cached in {cdir}")
            except Exception:
                traceback.print_exc()
                log(f"busy: could not write cache {cdir}")
        return Idle(jpgs, motions, name="busy", landmarks=pts), y, tools(info["curve"])

    def _load(self, path):
        t0 = time.monotonic()
        key = (os.path.realpath(path), os.path.getmtime(path) if os.path.exists(path) else None)
        if self.loaded and key == self.loaded_key:
            log(f"character {path} already loaded")
            self.pose = ""                  # a load resets the pose (smoothly, through _pose_step)
            self.send({"ev": "ready", "fps": FPS, "w": W, "h": H})
            return
        path = load_image(path)
        e = self.engine
        e.prepare(path)
        idle, lm_proc, cdir, ref = None, None, None, self._ref_rgb()
        if IDLE_MODE == "legacy":
            idle = self._legacy_idle()
        else:
            cdir = os.path.join(IDLE_CACHE, self._idle_key(path)) if IDLE_CACHE else None
            idle = self._idle_cached(cdir)
            if idle is None:            # face landmarks (CPU, other venv) run while the speech shapes compile
                ref_png = os.path.join("/opt/tutor/models/cache", f"flashhead_idle_ref_{os.getpid()}.png")
                os.makedirs(os.path.dirname(ref_png), exist_ok=True)
                cv2.imwrite(ref_png, cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
                lm_proc = start_landmarks(ref_png)
        t_idle = time.monotonic() - t0
        # ---- warm up / compile every chunk shape used for speech
        win = int(AUDIO_CTX_S * SR)
        rng2 = np.random.default_rng(1)
        speechish = (rng2.standard_normal(win).astype(np.float32) * 0.05)
        m = idle.motion[0] if idle is not None else e.encode_motion([ref] * MOTION_FRAMES)
        for c in sorted({8, 16, 24} | set(RAMP) | {CHUNK}):
            for _ in range(2):
                emb = e.audio_embedding(speechish, MOTION_FRAMES + c, LOOKAHEAD)
                v, fr = e.generate(emb, 2 + c // 8, m)
                e.motion_from(v, MOTION_FRAMES + c - 3)
            e.torch.cuda.synchronize()
        t_warm = time.monotonic() - t0 - t_idle
        if idle is None:
            t1 = time.monotonic()
            try:
                idle = self._live_idle(path, ref, lm_proc, cdir)
            except Exception:
                traceback.print_exc()
                log("idle: live loop failed, falling back to the legacy idle loop")
                e.torch.cuda.empty_cache()
                idle = self._legacy_idle()
            t_idle += time.monotonic() - t1
        busy, y_busy, tools, t1 = None, None, None, time.monotonic()
        if BUSY and IDLE_MODE != "legacy" and idle.name == "" and idle.landmarks is not None:
            try:
                busy, y_busy, tools = self._busy_idle(path, ref, idle)
            except Exception:
                traceback.print_exc()
                log("busy: failed, pose 'busy' not available")
                e.torch.cuda.empty_cache()
        if busy is not None:                # (a turn that starts during a pose transition encodes its motion frames)
            e.encode_motion([ref] * MOTION_FRAMES)
        t_busy = time.monotonic() - t1
        self.pose = ""
        ysets, loops = {"": e.y}, {"": idle}
        if busy is not None:
            ysets["busy"] = {n: y_busy[:, :, :n].contiguous() for n in (3, 4, 5)}
            loops["busy"] = busy
        with self.lock:
            self.ysets, self.loops, self.pose_tools = ysets, loops, tools
            self._set_idle(idle, 0, [])
            self.speaking = False
            self.resume_at = 0.0
        self.loaded = True
        self.loaded_key = key
        log(f"character {path} ready: idle loop {idle.n} frames ({t_idle:.1f}s), "
            + (f"busy loop {busy.n} frames ({t_busy:.1f}s), " if busy is not None else "") + f"warm-up {t_warm:.1f}s, "
            + f"total load {time.monotonic() - t0:.1f}s, VRAM peak {e.torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        self.send({"ev": "ready", "fps": FPS, "w": W, "h": H})

    # ---------------- sender thread (JPEG encode + send, in order)
    def _send_loop(self):
        while True:
            kind, ep, tid, data = self.sendq.get()
            if ep != self.epoch:
                continue
            if kind == "done":
                self.send({"ev": "done", "id": tid})
                continue
            start, frames = data
            for k, fr in enumerate(frames):
                if ep != self.epoch:
                    break
                j = jpeg(fr)
                if ep != self.epoch:
                    break
                with self.lock:
                    if not self.speaking and self.turn_t_first_frame is None:
                        self.speaking = True
                        self.turn_t_first_frame = time.monotonic()
                    self.turn_sent[start + k] = j
                self.send({"ev": "frame", "id": tid, "idx": start + k}, j)

    # ---------------- idle thread: real-time 25 fps
    def _idle_loop(self):
        nxt = time.monotonic()
        while True:
            nxt += 1.0 / FPS
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            elif d < -0.5:
                nxt = time.monotonic()
            if self.idle is None or self.conn is None:
                continue
            with self.lock:
                if self.speaking:
                    if time.monotonic() < self.resume_at:
                        continue
                    self.speaking = False
                sw = self.switch
                if sw is not None and not self.idle_prefix and self.idle is sw["old"] and self.idle_pos == sw["s"]:
                    self.idle, self.idle_pos, self.idle_prefix = sw["target"], sw["pos"], list(sw["jpg"])
                    self.trans, self.switch = sw, None
                if self.idle_prefix:
                    j = self.idle_prefix.pop(0)
                    if not self.idle_prefix:
                        self.trans = None
                else:
                    j = self.idle.jpg[self.idle_pos]
                    self.idle_pos = (self.idle_pos + 1) % self.idle.n
            self.send({"ev": "idle"}, j)


if __name__ == "__main__":
    w = AvatarWorker()
    protocol.serve("avatar_flashhead", w.on_connect, w.on_message, w.on_disconnect)
