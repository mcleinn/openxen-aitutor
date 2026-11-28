"""Streaming AVTR-1 (Avaturn) avatar worker (avatar side of /opt/tutor/workers/protocol.py).

Start:  /opt/tutor/workers/avatar_avtr1/.venv/bin/python /opt/tutor/workers/avatar_avtr1/worker.py
Setup (once, needs HF access to the gated repo avaturn-live/avtr-1 -> `hf auth login` or HF_TOKEN):
        .venv/bin/python worker.py --setup      # download artifacts + build TRT engines for this GPU

Model: upstream code in /opt/tutor/third_party/avtr-1 (package `avtr1_renderer`, imported as a library;
we do not use its pixi env or its WebRTC streamer). Per 5-frame chunk the model takes 6480 samples
(5 "current" frames + 5 lookahead frames + 80) of BOTH the avatar's own speech track and the
other party's ("listen") track, plus an autoregressive state, and returns 5 motion frames that the
LivePortrait-style renderer turns into images. The model itself has no clock; it is a pure function
(chunk, state) -> (frames, state'). This worker therefore runs ONE continuous generation stream:

  * Stream frame index F (always a multiple of 5) + immutable state after frame F. Every chunk
    advances F by 5 and the state is snapshotted at each boundary (states are immutable dataclasses
    of small CUDA tensors, so a snapshot is just a reference).
  * A timeline maps stream frames to wall time: due(f) = t_a + (f - F_a)/25.
  * Idle/listening: when no turn is in progress, a chunk is generated just in time (shortly before
    due(F)) with speech = silence and listen = the user's mic audio delayed by AVTR1_LISTEN_DELAY
    (default 0.5 s, so the model gets its current + lookahead window of mic audio); its frames are
    sent as {"ev":"idle"} at their due times (real-time 25 fps).
  * Speaking: a turn starts at the current stream position F (turn frame n == stream frame
    start+n). Chunks are generated AS SOON AS their audio exists - not paced to real time - so
    speech frames run ahead of the wall clock at the rate the TTS delivers audio (~1.5x) and are
    sent immediately. Chunk k is generated when audio up to its full lookahead exists, or the turn
    is final, or (deadline mode) when its 5 current frames + AVTR1_MIN_LOOKAHEAD frames exist and
    the chunk is about to be needed for playback. The very first chunk of a turn is always
    "needed", so first-frame latency ~= time until (5 + AVTR1_MIN_LOOKAHEAD) frames of audio exist
    + one chunk of compute. Frames of the last chunk beyond the turn's end were generated with
    silent speech and are emitted as idle frames (after the turn's playback), so motion stays
    continuous. The timeline is re-anchored on the first speech frame, so idle resumes when the
    client has finished playing the turn.
  * flush: pending turns are dropped, the state is rolled back to the chunk boundary B >= the
    frame currently being played (at most 4 frames ahead); the <= 4 already rendered frames between
    are re-sent as idle so the face relaxes from the exact pose on screen; idle resumes immediately.
  * Turn start mid-chunk: if none of the last idle chunk's frames were sent yet, it is rolled back
    and regenerated as speech; otherwise its remaining (<= 4) idle frames are sent immediately.

Output: the character image keeps its own aspect ratio (scaled so the long side <= AVTR1_MAX_DIM,
default 1280, even dims); RGB images keep their real background (no matting needed).

Env: AVTR1_STORAGE (default /opt/tutor/models/avtr1), AVTR1_ENGINES (/opt/tutor/models/avtr1_engines),
AVTR1_LISTEN_DELAY (0.5), AVTR1_MIN_LOOKAHEAD (2 frames), AVTR1_MAX_DIM (1280), AVTR1_JPEG_Q (85),
AVTR1_CFG_SELF / AVTR1_CFG_OTHER / AVTR1_CFG_KP (2.0 / 2.0 / 3.0).
"""
import os

os.environ.setdefault("HF_HOME", "/opt/tutor/models")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("AVTR1_LOCAL_STORAGE", os.environ.get("AVTR1_STORAGE", "/opt/tutor/models/avtr1"))

import collections  # noqa: E402
import glob  # noqa: E402
import math  # noqa: E402
import queue  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/opt/tutor/workers")
import protocol  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

NAME = "avatar_avtr1"
FPS = 25
SR = 16000
FRAME_LEN = 640           # samples per video frame
CHUNK = 5                 # frames per model chunk
STEP = CHUNK * FRAME_LEN  # 3200 samples
WINDOW = 2 * STEP + 80    # 6480 samples: current 5 + future 5 frames + 80-sample shift

UPSTREAM = Path("/opt/tutor/third_party/avtr-1")
STORAGE_ROOT = Path(os.environ["AVTR1_LOCAL_STORAGE"]) / "main"
ENGINES = Path(os.environ.get("AVTR1_ENGINES", "/opt/tutor/models/avtr1_engines"))
CHAR_DIR = Path("/opt/tutor/characters")

LISTEN_DELAY = float(os.environ.get("AVTR1_LISTEN_DELAY", "0.5"))
MIN_LOOKAHEAD = int(os.environ.get("AVTR1_MIN_LOOKAHEAD", "2"))
MAX_DIM = int(os.environ.get("AVTR1_MAX_DIM", "1280"))
JPEG_Q = int(os.environ.get("AVTR1_JPEG_Q", "85"))
CFG = dict(cfg_self_audio=float(os.environ.get("AVTR1_CFG_SELF", "2.0")),
           cfg_other_audio=float(os.environ.get("AVTR1_CFG_OTHER", "2.0")),
           cfg_kp=float(os.environ.get("AVTR1_CFG_KP", "3.0")))


def log(*a):
    print(f"[{NAME} {time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- setup (--setup)
_RUNTIME_ONNX = ["insightface_det", "landmark106", "landmark203", "appearance_extractor", "motion_extractor"]
_BUILD_ONNX = ["decoder_onnx", "warp_network_onnx", "stitch_network_onnx"]
_GATED = ["hubert_onnx", "avtr1_scripted"]  # only these come from the gated avaturn-live/avtr-1 repo


def _link_engine_dirs():
    """Engines are built under STORAGE_ROOT/*_cc by upstream; keep them in ENGINES via symlinks."""
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    for d in ("renderer_runtime_artifacts_cc", "speech2motion_runtime_artifacts_cc"):
        (ENGINES / d).mkdir(parents=True, exist_ok=True)
        link = STORAGE_ROOT / d
        if not link.exists() and not link.is_symlink():
            link.symlink_to(ENGINES / d)


def build_plugin(dest: Path):
    """Compile the GridSample3D TRT plugin. Needs (all already on this box, see report):
    /opt/tutor/.tools/cuda-12.8-redist (NVIDIA redist cuda_nvcc+cuda_cudart+cuda_cccl 12.8 tarballs),
    /opt/tutor/third_party/grid-sample3d-trt-plugin, /opt/tutor/third_party/TensorRT-10.16/include."""
    import tensorrt_libs
    cuda = Path("/opt/tutor/.tools/cuda-12.8-redist")
    src = Path("/opt/tutor/third_party/grid-sample3d-trt-plugin/src")
    inc = Path("/opt/tutor/third_party/TensorRT-10.16/include")
    lib = Path(tensorrt_libs.__file__).parent
    obj = ENGINES / "plugin" / "obj"
    obj.mkdir(parents=True, exist_ok=True)
    arch = []
    for a in ("80", "86", "89", "90", "120"):
        arch += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
    arch += ["-gencode", "arch=compute_120,code=compute_120"]
    subprocess.run([str(cuda / "bin/nvcc"), "-O3", "-std=c++17", "-Xcompiler", "-fPIC", f"-I{src}", f"-I{inc}", *arch,
                    "-c", str(src / "grid_sample_3d.cu"), "-o", str(obj / "gs.o")], check=True)
    subprocess.run(["g++", "-O2", "-std=c++17", "-fPIC", f"-I{src}", f"-I{inc}", f"-I{cuda}/include", "-c",
                    str(src / "grid_sample_3d_plugin.cpp"), "-o", str(obj / "plugin.o")], check=True)
    out = ENGINES / "plugin" / "libgrid_sample_3d_plugin_trt10_sm120.so"
    subprocess.run(["g++", "-shared", "-o", str(out), str(obj / "gs.o"), str(obj / "plugin.o"), f"-L{lib}",
                    "-l:libnvinfer.so.10", f"-L{cuda}/lib", "-lcudart_static", "-lrt", "-lpthread", "-ldl",
                    f"-Wl,-rpath,{lib}"], check=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, dest)
    log(f"built grid_sample_3d plugin -> {dest}")


def setup():
    from avtr1_renderer.avtr1_artifact_manager import get_artifact_manager, get_storage_root

    _link_engine_dirs()
    mgr = get_artifact_manager()
    for name in _RUNTIME_ONNX + _BUILD_ONNX:
        log("artifact", name, "->", mgr.get_artifact_path(name))
    plugin = mgr.storage_path("warp_plugin")
    if not plugin.exists():
        # Upstream's prebuilt plugin is in the gated repo; Ditto's public copy links libnvinfer.so.8 (TRT 8) and is
        # unusable with TRT 10. Build github.com/SeanWangJS/grid-sample3d-trt-plugin for TRT 10 incl. sm_120.
        build_plugin(plugin)
    missing_gated = []
    for name in _GATED:
        try:
            log("artifact", name, "->", mgr.get_artifact_path(name))
        except Exception as e:  # noqa: BLE001
            missing_gated.append(name)
            log(f"!! cannot download gated artifact {name}: {type(e).__name__}: {str(e)[:200]}")
    py, scripts = sys.executable, UPSTREAM / "scripts"
    env = dict(os.environ)

    def run(*args):
        log("running", " ".join(map(str, args)))
        subprocess.run([py, *map(str, args)], check=True, env=env, cwd=str(UPSTREAM))

    if not (ENGINES / "renderer_runtime_artifacts_cc/decoder_b5_fp16.engine").exists():
        run(scripts / "build_renderer_engines.py", "decoder")
    if not (ENGINES / "renderer_runtime_artifacts_cc/stitch_network_b5_fp16.engine").exists():
        run(scripts / "build_renderer_engines.py", "stitch")
    if not (ENGINES / "renderer_runtime_artifacts_cc/warp_network_b5_fp16.engine").exists():
        run(scripts / "build_renderer_engines.py", "warp", "--warp-plugin", plugin)
    if "hubert_onnx" not in missing_gated and not (ENGINES / "speech2motion_runtime_artifacts_cc/hubert_lbs_fp16.engine").exists():
        run(scripts / "build_hubert_engine.py")
    if "avtr1_scripted" not in missing_gated and not (ENGINES / "speech2motion_runtime_artifacts_cc/avtr1_decode_fp16.engine").exists():
        run(scripts / "build_avtr1_engines.py")
    norm = get_storage_root() / "avtr1_normalizer.safetensors"
    if norm.exists() and not (ENGINES / norm.name).exists():
        shutil.copy2(norm, ENGINES / norm.name)
    if missing_gated:
        log("SETUP INCOMPLETE: accept the licence at https://huggingface.co/avaturn-live/avtr-1 and log in "
            "(HF_HOME=/opt/tutor/models .venv/bin/hf auth login, or export HF_TOKEN), then rerun --setup")
        sys.exit(2)
    log("setup complete")


# --------------------------------------------------------------------------- model wrapper
class Model:
    """AVTR-1 motion generator + renderer, built from local files only (no implicit downloads)."""

    def __init__(self):
        import torch
        from avtr1_renderer.avatar_loader import AvatarLoader
        from avtr1_renderer.avtr1_artifact_manager import get_artifact_manager, get_trt_engine_path
        from avtr1_renderer.avtr1_motion_generator import AVTR1MotionGenerator, Normalizer
        from avtr1_renderer.models.avtr1 import (Avtr1DecodeInput, Avtr1DecodeOutput, Avtr1EncodeInput,
                                                 Avtr1EncodeOutput)
        from avtr1_renderer.models.decoder import DecoderInput, DecoderOutput
        from avtr1_renderer.models.hubert import HubertInput, HubertOutput
        from avtr1_renderer.models.stitch import StitchInput, StitchOutput
        from avtr1_renderer.models.warp import WarpInput, WarpOutput
        from avtr1_renderer.runtime import load_engine

        self.torch = torch
        _link_engine_dirs()
        mgr = get_artifact_manager()

        def need(p: Path, hint="run: .venv/bin/python worker.py --setup"):
            if not p.exists():
                raise RuntimeError(f"missing {p} ({hint})")
            return p

        def engine_or_onnx(engine: str, onnx: str, **kw):
            e = get_trt_engine_path(engine)
            path = e if e.is_file() else need(mgr.storage_path(onnx))
            log(f"{engine}: {path.name}")
            return path

        t0 = time.time()
        if os.environ.get("AVTR1_STUB_MOTION") == "1":
            log("!!! AVTR1_STUB_MOTION=1: TEST-ONLY stub motion (NOT AVTR-1): loudness-driven mouth + sway")
            self.mg = StubMotionGenerator()
        else:
            enc_p, dec_p = need(get_trt_engine_path("avtr1_encode")), need(get_trt_engine_path("avtr1_decode"))
            norm_p = STORAGE_ROOT / "avtr1_normalizer.safetensors"
            if not norm_p.exists():
                norm_p = need(ENGINES / "avtr1_normalizer.safetensors")
            self.mg = AVTR1MotionGenerator(
                hubert=load_engine(engine_or_onnx("hubert_lbs", "hubert_onnx"), HubertInput, HubertOutput),
                encode_engine=load_engine(enc_p, Avtr1EncodeInput, Avtr1EncodeOutput),
                decode_engine=load_engine(dec_p, Avtr1DecodeInput, Avtr1DecodeOutput),
                normalizer=Normalizer.from_safetensors(norm_p),
            )
        # SPADE decoder: TRT if the engine exists AND passes a one-time numerical check against ONNX Runtime
        # (on sm_120 + TRT 10.12 the Myelin InstanceNorm kernel fails at runtime with CUDA error 720 and
        # silently returns garbage); otherwise ONNX Runtime CUDA EP.
        dec_e, dec_onnx = get_trt_engine_path("decoder"), need(mgr.storage_path("decoder_onnx"))
        self.decoder = None
        if dec_e.is_file():
            trt_dec = load_engine(dec_e, DecoderInput, DecoderOutput)
            if verify_decoder(trt_dec, dec_e, dec_onnx):
                self.decoder = trt_dec
                log("decoder: TRT (verified)")
            else:
                del trt_dec
        if self.decoder is None:
            self.decoder = load_engine(dec_onnx, DecoderInput, DecoderOutput)
            log("decoder: ONNX Runtime CUDA EP")
        # warp: only TRT works (the 3-D grid_sample is unsupported by TRT's native layer and by ORT's CUDA EP)
        warp_e = get_trt_engine_path("warp_network")
        plugin = mgr.storage_path("warp_plugin")
        self.warp = load_engine(need(warp_e), WarpInput, WarpOutput, plugin_files=[str(need(plugin))])
        log("warp_network: TRT + grid_sample_3d plugin")
        self.stitch = load_engine(engine_or_onnx("stitch_network", "stitch_network_onnx"), StitchInput, StitchOutput)
        mask = mgr.storage_path("pasteback_mask")
        self.loader = AvatarLoader(
            engine_files={n: need(mgr.storage_path(n)) for n in _RUNTIME_ONNX},
            mask_template_path=mask if mask.exists() else None,
        )
        log(f"engines loaded in {time.time() - t0:.1f}s")
        self.avatar = None
        self.size = (0, 0)
        self._bg = None
        self._tmp = tempfile.mkdtemp(prefix="avtr1_")

    # -- character
    def load_character(self, path: str):
        img = None
        if Path(path).suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".avi"):
            cap = cv2.VideoCapture(path)
            ok, img = cap.read()
            cap.release()
            if not ok:
                raise RuntimeError(f"cannot read a frame from video {path}")
        else:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"cannot read image {path}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:  # flatten alpha over white -> RGB path keeps the background, no MODNet needed
            a = img[:, :, 3:4].astype(np.float32) / 255.0
            img = (img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)).astype(np.uint8)
        h, w = img.shape[:2]
        s = min(1.0, MAX_DIM / max(h, w))
        oh, ow = int(round(h * s)) // 2 * 2, int(round(w * s)) // 2 * 2
        img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA) if (oh, ow) != (h, w) else img
        p = os.path.join(self._tmp, "character.png")
        cv2.imwrite(p, img)
        self.loader.out_h, self.loader.out_w, self.loader.max_dim = oh, ow, max(oh, ow)
        t0 = time.time()
        self.avatar = self.loader.load(p, avatar_id="character")
        self.size = (ow, oh)
        self._bg = self.torch.ones((1, 3, oh, ow), dtype=self.torch.float32, device="cuda")
        log(f"character {path} -> {ow}x{oh} in {time.time() - t0:.2f}s")

    def initial_state(self):
        return self.mg.initial_state(self.avatar)

    # -- one chunk: returns (next_state, iterator of HxWx3 uint8 RGB numpy frames)
    def chunk(self, state, speech: np.ndarray, listen: np.ndarray):
        from avtr1_renderer.renderer import render_chunk_streaming
        from avtr1_renderer.types import Chunk, RenderOptions

        torch = self.torch
        with torch.inference_mode():
            motions, nxt = self.mg.generate_chunk(Chunk(audio_speech=speech, audio_listen=listen),
                                                  self.avatar, state, RenderOptions(bg_id="x", **CFG))

        def frames():
            with torch.inference_mode():
                for rgb, _alpha in render_chunk_streaming(motions, self.avatar, self._bg, stitch=self.stitch,
                                                          warp=self.warp, decoder=self.decoder, matting=None):
                    yield (rgb[0].clamp(0, 1).mul(255).round().to(torch.uint8)
                           .permute(1, 2, 0).contiguous().cpu().numpy())
        return nxt, frames()


class StubMotionGenerator:
    """TEST-ONLY stand-in for AVTR1MotionGenerator (same interface), used to exercise the streaming
    logic + renderer while the gated AVTR-1 weights are unavailable. Mouth opening follows the speech
    track's per-frame RMS; head yaw sways slowly, more when the listen track is loud. NOT lip-sync."""

    chunk_size, future_size, frame_len, audio_shift = CHUNK, CHUNK, FRAME_LEN, 80

    def initial_state(self, avatar):
        return 0  # frame counter (immutable -> snapshots work)

    def generate_chunk(self, chunk, avatar, state, options=None):
        import roma
        import torch
        from avtr1_renderer.components.liveportrait.motion_stitch import MotionFrame
        from avtr1_renderer.constants import LIPSYNC_COORDS

        idx = list(LIPSYNC_COORDS)
        base = avatar.kp_info.exp.flatten(1)[:, idx]
        rv0 = roma.rotmat_to_rotvec(avatar.kp_info.R)
        Rs, ex = [], []
        for i in range(CHUNK):
            sp = chunk.audio_speech[i * FRAME_LEN:(i + 1) * FRAME_LEN]
            ls = chunk.audio_listen[i * FRAME_LEN:(i + 1) * FRAME_LEN]
            m = min(1.0, float(np.sqrt(np.mean(sp ** 2))) * 12)
            amp = 0.04 + min(0.08, float(np.sqrt(np.mean(ls ** 2))) * 2)
            t = (state + i) / FPS
            Rs.append(roma.rotvec_to_rotmat(rv0 + torch.tensor([[0.0, amp * math.sin(2 * math.pi * 0.25 * t), 0.0]],
                                                                device="cuda")))
            e = base.clone()
            for c in (58, 61):
                e[0, idx.index(c)] += 0.05 * m
            ex.append(e)
        return MotionFrame(R=torch.cat(Rs), exp=torch.cat(ex)), state + CHUNK


def verify_decoder(trt_dec, engine_path: Path, onnx_path: Path) -> bool:
    """Compare the TRT decoder with ONNX Runtime (CPU, fp32) on a fixed random input; cache the verdict."""
    import torch
    from avtr1_renderer.models.decoder import DecoderInput

    st = engine_path.stat()
    marker = engine_path.with_name(engine_path.name + ".verified")
    key = f"{st.st_size}:{int(st.st_mtime)}"
    if marker.exists():
        ok, k = marker.read_text().split()[:2]
        if k == key:
            return ok == "ok"
    import onnxruntime as ort
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(1, 256, 64, 64, generator=g) * 0.5)
    out = trt_dec(DecoderInput(feature=x.cuda().contiguous())).output
    torch.cuda.synchronize()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    del sess
    err = float(np.abs(out.float().cpu().numpy() - ref).mean())
    ok = bool(np.isfinite(err) and err < 0.02)
    log(f"decoder TRT check: mean abs err vs ORT fp32 = {err:.4f} -> {'ok' if ok else 'BROKEN, using ORT'}")
    marker.write_text(f"{'ok' if ok else 'bad'} {key} {err:.5f}\n")
    return ok


def to_jpeg(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    return buf.tobytes()


# --------------------------------------------------------------------------- audio buffers
class MicBuffer:
    """User mic audio mapped onto wall-clock time (sample i played at base_t + i/SR)."""

    KEEP = 12 * SR

    def __init__(self):
        self.base_t = None
        self.start = 0                      # absolute index of buf[0]
        self.buf = np.zeros(0, np.float32)

    def append(self, pcm: np.ndarray, t_arrival: float):
        n = len(pcm)
        if self.base_t is None:
            self.base_t = t_arrival - n / SR
        end = self.start + len(self.buf)
        expected_end = (t_arrival - self.base_t) * SR
        if expected_end - (end + n) > 0.25 * SR:      # gap in the mic stream -> fill with silence
            self.buf = np.concatenate([self.buf, np.zeros(int(expected_end - n - end), np.float32)])
        elif (end + n) - expected_end > 1.0 * SR:     # mic running ahead of the clock -> re-anchor
            self.base_t = t_arrival - (end + n) / SR
        self.buf = np.concatenate([self.buf, pcm])
        if len(self.buf) > self.KEEP:
            cut = len(self.buf) - self.KEEP
            self.buf, self.start = self.buf[cut:], self.start + cut

    def window(self, t_start: float, n: int) -> np.ndarray:
        out = np.zeros(n, np.float32)
        if self.base_t is None:
            return out
        i0 = int(round((t_start - self.base_t) * SR)) - self.start
        a, b = max(i0, 0), min(i0 + n, len(self.buf))
        if b > a:
            out[a - i0:b - i0] = self.buf[a:b]
        return out


class Turn:
    def __init__(self, tid):
        self.id = tid
        self.parts: list[np.ndarray] = []
        self.audio = np.zeros(0, np.float32)
        self.final = False
        self.start_frame = None   # stream frame of turn frame 0 (None = not started)
        self.next_chunk = 0
        self.t_first_audio = None
        self.t_first_frame = None

    def add(self, pcm: np.ndarray, final: bool):
        if len(pcm):
            self.parts.append(pcm)
        self.final = self.final or final

    def samples(self) -> np.ndarray:
        if self.parts:
            self.audio = np.concatenate([self.audio, *self.parts])
            self.parts = []
        return self.audio

    def n_frames(self):
        return math.ceil(len(self.samples()) / FRAME_LEN)


# --------------------------------------------------------------------------- worker
class Worker:
    SNAPSHOTS = 16

    def __init__(self):
        self.inbox: "queue.Queue" = queue.Queue()
        self.flush_evt = threading.Event()
        self.lock = threading.Lock()
        self.conn = None
        self.model: Model | None = None
        self.ready_info = None
        self.flushed_ids = collections.deque(maxlen=256)
        self.chunk_ms = collections.deque(maxlen=20)
        self.reset_stream()

    # ------------------------------------------------------------ protocol (event-loop thread)
    def on_connect(self, conn):
        with self.lock:
            self.conn = conn
            info = self.ready_info
        self.inbox.put(("connect", conn))
        if info:
            conn.send(info)

    def on_message(self, conn, header, payload):
        op = header.get("op")
        now = time.monotonic()
        if op == "listen":
            self.inbox.put(("listen", payload, now))
        elif op == "audio":
            self.inbox.put(("audio", header.get("id"), bool(header.get("final")), payload, now))
        elif op == "flush":
            self.flush_evt.set()
            self.inbox.put(("flush", now))
        elif op == "load":
            self.inbox.put(("load", header.get("character")))
        else:
            conn.send({"ev": "error", "msg": f"unknown op {op!r}"})

    def on_disconnect(self, conn):
        with self.lock:
            if self.conn is conn:
                self.conn = None
        self.inbox.put(("disconnect", conn))

    def send(self, header, payload=b""):
        c = self.conn
        if c is not None:
            c.send(header, payload)

    # ------------------------------------------------------------ stream state (worker thread)
    def reset_stream(self):
        self.F = 0
        self.state = None
        self.snaps: collections.OrderedDict = collections.OrderedDict()
        self.recent_jpeg: dict[int, bytes] = {}
        self.out_q: collections.deque = collections.deque()   # (stream frame, jpeg) idle frames awaiting due time
        self.F_a, self.t_a = 0, time.monotonic()
        self.turns: collections.deque[Turn] = collections.deque()
        self.speech_end = None   # stream frame after the last speech frame sent
        self.mic = MicBuffer()

    def due(self, f):
        return self.t_a + (f - self.F_a) / FPS

    def anchor(self, f, t):
        self.F_a, self.t_a = f, t

    def snapshot(self):
        self.snaps[self.F] = self.state
        while len(self.snaps) > self.SNAPSHOTS:
            self.snaps.popitem(last=False)
        for k in [k for k in self.recent_jpeg if k < self.F - 3 * CHUNK]:
            del self.recent_jpeg[k]

    def rollback_to(self, B):
        self.state, self.F = self.snaps[B], B
        for k in [k for k in self.snaps if k > B]:
            del self.snaps[k]

    def gen_lead(self):
        ms = max(self.chunk_ms) if self.chunk_ms else 120.0
        return ms / 1000.0 * 1.3 + 0.03

    # ------------------------------------------------------------ main loop
    def load_default(self):
        cands = [CHAR_DIR / n for n in ("default.png", "default.jpg", "default.jpeg")]
        path = next((p for p in cands if p.exists()), None)
        if path is None:     # no default.*: warm up with any tutor image; the orchestrator loads the right one
            path = next(iter(sorted(p for p in CHAR_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))), None)
        if path is None:
            path = CHAR_DIR / "default_avtr1.png"
            if not path.exists():
                src = sorted(glob.glob(str(STORAGE_ROOT / "avatars_artifacts/reference_frames/maria.png"))) or \
                    sorted(glob.glob(str(STORAGE_ROOT / "avatars_artifacts/reference_frames/*.png")))
                if not src:
                    raise RuntimeError("no default character and no upstream reference frames downloaded")
                CHAR_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src[0], path)
                log(f"copied upstream sample portrait {src[0]} -> {path}")
        self.load_character(str(path))

    def load_character(self, path):
        self.model.load_character(path)
        self.reset_stream_keep_mic()
        w, h = self.model.size
        # warm-up: two silent chunks (TRT contexts, allocator, cuDNN)
        st = self.model.initial_state()
        z = np.zeros(WINDOW, np.float32)
        for _ in range(3):
            t0 = time.perf_counter()
            st, it = self.model.chunk(st, z, z)
            for rgb in it:
                to_jpeg(rgb)
            self.chunk_ms.append((time.perf_counter() - t0) * 1000)
        log(f"warm-up chunk times (ms): {[round(x) for x in self.chunk_ms]}")
        with self.lock:
            self.ready_info = {"ev": "ready", "fps": FPS, "w": w, "h": h}
        self.send(self.ready_info)

    def reset_stream_keep_mic(self):
        mic = self.mic
        self.reset_stream()
        self.mic = mic
        self.state = self.model.initial_state()
        self.snapshot()
        self.anchor(0, time.monotonic())

    def run(self):
        import torch
        torch.set_num_threads(4)
        try:
            self.model = Model()
            self.load_default()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            log(f"MODEL LOAD FAILED: {e}")
            with self.lock:
                self.ready_info = None
            self.fatal = str(e)
            # keep serving so the orchestrator gets an error instead of a hang
            while True:
                item = self.inbox.get()
                if item[0] in ("connect", "load"):
                    self.send({"ev": "error", "msg": f"avatar_avtr1 not available: {e}"})
        while True:
            try:
                self.step()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.send({"ev": "error", "msg": f"avtr1 worker error: {e}"})
                time.sleep(0.2)

    def handle(self, item):
        kind = item[0]
        if kind == "listen":
            self.mic.append(np.frombuffer(item[1], np.int16).astype(np.float32) / 32768.0, item[2])
        elif kind == "audio":
            _, tid, final, payload, t = item
            if tid in self.flushed_ids:
                return
            turn = next((x for x in self.turns if x.id == tid), None)
            if turn is None:
                turn = Turn(tid)
                turn.t_first_audio = t
                self.turns.append(turn)
            turn.add(np.frombuffer(payload, np.int16).astype(np.float32) / 32768.0, final)
        elif kind == "flush":
            self.do_flush(item[1])
        elif kind == "load":
            try:
                self.load_character(item[1])
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.send({"ev": "error", "msg": f"load failed: {e}"})
                if self.model.avatar is not None and self.ready_info:
                    self.send(self.ready_info)
        elif kind == "connect":
            self.out_q.clear()
            self.anchor(self.F, time.monotonic())
        elif kind == "disconnect":
            for t in self.turns:
                self.flushed_ids.append(t.id)
            self.turns.clear()
            self.out_q.clear()

    def do_flush(self, t_flush):
        self.flush_evt.clear()
        had = bool(self.turns)
        for t in self.turns:
            self.flushed_ids.append(t.id)
        self.turns.clear()
        now = time.monotonic()
        playing = self.speech_end is not None and self.due(self.speech_end) > now
        if not had and not playing:
            return
        # frame currently on screen (client plays speech frames on the timeline anchored at frame 0)
        P = min(self.F, max(self.F_a, self.F_a + int((now - self.t_a) * FPS)))
        B = min((k for k in self.snaps if k >= P), default=self.F)
        relax = [(f, self.recent_jpeg[f]) for f in range(P, B) if f in self.recent_jpeg]
        self.rollback_to(B)
        self.out_q.clear()
        self.anchor(P, now)
        self.out_q.extend(relax)
        self.speech_end = None
        log(f"flush: rolled back to frame {B} (screen at {P}), {len(relax)} relax frames, "
            f"{(time.monotonic() - t_flush) * 1000:.0f}ms after flush")

    def emit_due(self):
        now = time.monotonic()
        while self.out_q and self.due(self.out_q[0][0]) <= now + 0.002:
            f, jpg = self.out_q.popleft()
            self.send({"ev": "idle"}, jpg)

    def step(self):
        # 1. drain inbox
        timeout = 0.0
        while True:
            try:
                item = self.inbox.get(timeout=timeout) if timeout else self.inbox.get_nowait()
            except queue.Empty:
                break
            self.handle(item)
            timeout = 0.0
        if self.conn is None or self.model.avatar is None:
            self.handle(self.inbox.get())
            return
        self.emit_due()
        now = time.monotonic()
        turn = self.turns[0] if self.turns else None

        # 2. speech
        if turn is not None:
            if turn.final and turn.n_frames() == 0 and turn.start_frame is None:
                self.send({"ev": "done", "id": turn.id})
                self.turns.popleft()
                return
            if self.speech_ready(turn, now):
                self.gen_speech(turn)
                return
            if turn.start_frame is not None:          # mid-turn, waiting for audio: no idle frames
                self.wait(0.005)
                return

        # 3. idle (just in time)
        if self.due(self.F) < now - 0.25:                # fell behind (e.g. after a long stall): re-anchor
            self.out_q.clear()
            self.anchor(self.F, now)
        if self.due(self.F) - now <= self.gen_lead():
            self.gen_idle()
            return
        nxt = self.due(self.F) - self.gen_lead()
        if self.out_q:
            nxt = min(nxt, self.due(self.out_q[0][0]))
        self.wait(max(0.0, min(nxt - time.monotonic(), 0.02 if turn is not None else 0.05)))

    def wait(self, dt):
        try:
            self.handle(self.inbox.get(timeout=max(dt, 0.0005)))
        except queue.Empty:
            pass

    # ------------------------------------------------------------ chunk generation
    def speech_ready(self, turn, now):
        have = len(turn.samples())
        k0 = turn.next_chunk * STEP
        if turn.final or have >= k0 + WINDOW:
            return True
        if have < k0 + STEP + MIN_LOOKAHEAD * FRAME_LEN + 80:
            return False
        if turn.start_frame is None:
            return True                                  # first chunk: always "needed now"
        return self.due(self.F) - now <= self.gen_lead()  # about to underrun: use partial lookahead

    def listen_window(self, f):
        return self.mic.window(self.due(f) - LISTEN_DELAY, WINDOW)

    def gen_idle(self):
        z = np.zeros(WINDOW, np.float32)
        f0 = self.F
        t0 = time.perf_counter()
        self.state, frames = self.model.chunk(self.state, z, self.listen_window(f0))
        self.F += CHUNK
        self.snapshot()
        for i, rgb in enumerate(frames):
            jpg = to_jpeg(rgb)
            self.recent_jpeg[f0 + i] = jpg
            self.out_q.append((f0 + i, jpg))
            self.emit_due()
        self.chunk_ms.append((time.perf_counter() - t0) * 1000)

    def gen_speech(self, turn):
        now = time.monotonic()
        if turn.start_frame is None:
            # start the turn at the current stream position
            if self.out_q and self.out_q[0][0] == self.F - CHUNK and (self.F - CHUNK) in self.snaps:
                self.rollback_to(self.F - CHUNK)      # nothing of the last idle chunk shown yet: redo as speech
                self.out_q.clear()
            while self.out_q:                          # else flush the remaining (<= 4) idle frames now
                self.send({"ev": "idle"}, self.out_q.popleft()[1])
            turn.start_frame = self.F
            self.anchor(self.F, now)
        k = turn.next_chunk
        audio = turn.samples()
        sp = np.zeros(WINDOW, np.float32)
        seg = audio[k * STEP:k * STEP + WINDOW]
        sp[:len(seg)] = seg
        f0 = self.F
        t0 = time.perf_counter()
        self.state, frames = self.model.chunk(self.state, sp, self.listen_window(f0))
        self.F += CHUNK
        self.snapshot()
        turn.next_chunk += 1
        n_total = turn.n_frames() if turn.final else None
        for i, rgb in enumerate(frames):
            if self.flush_evt.is_set():
                break                                   # abort mid-chunk; do_flush rolls back
            n = k * CHUNK + i
            jpg = to_jpeg(rgb)
            self.recent_jpeg[f0 + i] = jpg
            if n_total is None or n < n_total:
                self.send({"ev": "frame", "id": turn.id, "idx": n}, jpg)
                self.speech_end = f0 + i + 1
                if n == 0:
                    turn.t_first_frame = time.monotonic()
                    self.anchor(f0, turn.t_first_frame)  # client starts playing the turn now
                    log(f"turn {turn.id}: first frame {(turn.t_first_frame - turn.t_first_audio) * 1000:.0f}ms "
                        f"after first audio ({len(audio) / SR:.2f}s audio buffered)")
            else:
                self.out_q.append((f0 + i, jpg))        # past the turn's end: silent-speech frames -> idle
        if self.flush_evt.is_set():
            return
        self.chunk_ms.append((time.perf_counter() - t0) * 1000)
        if n_total is not None and turn.next_chunk * CHUNK >= n_total:
            self.send({"ev": "done", "id": turn.id})
            log(f"turn {turn.id}: done, {n_total} frames ({len(audio) / SR:.2f}s) in "
                f"{time.monotonic() - turn.t_first_audio:.2f}s since first audio")
            self.turns.popleft()


def main():
    if "--setup" in sys.argv:
        setup()
        return
    w = Worker()
    threading.Thread(target=w.run, name="avtr1-gen", daemon=True).start()
    protocol.serve(NAME, w.on_connect, w.on_message, w.on_disconnect)


if __name__ == "__main__":
    main()
