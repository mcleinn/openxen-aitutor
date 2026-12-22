"""Video tutor orchestrator: browser <-> (VAD + Parakeet) -> Claude CLI -> TTS worker -> avatar worker -> browser.

One call at a time. See /opt/tutor/README.md and workers/protocol.py.
"""
import asyncio
import collections
import csv
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request
import wave

sys.path.insert(0, "/opt/dashboard/monitoring/gpu-gateway")
import gpu_client

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

ROOT = os.environ.get("TUTOR_ROOT", "/opt/tutor")
sys.path.insert(0, os.path.join(ROOT, "workers"))
import protocol  # noqa: E402
import llm as llm_mod  # noqa: E402
import calllog  # noqa: E402

STATIC = os.path.join(ROOT, "app", "static")
CHAR_DIR = os.path.join(ROOT, "characters")
LOG_DIR = os.path.join(ROOT, "logs")
OLLAMA = os.environ.get("TUTOR_OLLAMA", gpu_client.URL)
GPU_YIELD_UNTIL = 0.0
FPS = 25
IDLE_RELEASE_S = int(os.environ.get("TUTOR_IDLE_RELEASE_S", "300"))   # free the GPU this long after a call
NEED_VRAM_MB = int(os.environ.get("TUTOR_NEED_VRAM_MB", "14000"))

TTS = "tts_qwen"
# name -> worker folder, label, kind of character file it needs, whether it wants the user's mic audio
AVATARS = {
    "flashhead": dict(dir="avatar_flashhead", label="SoulX-FlashHead Lite", needs="image", listen=False),
    "avtr1": dict(dir="avatar_avtr1", label="AVTR-1 (listens)", needs="image", listen=True,
                  # gated weights: only present after the Hugging Face licence + `worker.py --setup`
                  requires="models/avtr1_engines/speech2motion_runtime_artifacts_cc/avtr1_decode_fp16.engine",
                  why="needs Hugging Face login"),
}

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_EXT = (".mp4", ".mov", ".webm")


def personas():
    """Tutors the page can offer. characters/personas.json gives each a name, gender, voice, an image
    and optionally a video (its first frame is used). Any other file in characters/ (an upload) is offered as
    its own tutor with the default voice."""
    os.makedirs(CHAR_DIR, exist_ok=True)
    try:
        with open(os.path.join(CHAR_DIR, "personas.json")) as f:
            out = json.load(f)
    except (OSError, ValueError):
        out = []
    files = {f for f in os.listdir(CHAR_DIR) if f.lower().endswith(IMAGE_EXT + VIDEO_EXT)}
    for p in out:
        for kind in ("image", "video"):
            if p.get(kind) not in files:
                p[kind] = ""
    used = {p[k] for p in out for k in ("image", "video")}
    for f in sorted(files - used):
        kind = "video" if f.lower().endswith(VIDEO_EXT) else "image"
        out.append({"id": f, "name": "Alex", "gender": "", "voice": "", "image": "", "video": "", kind: f,
                    "label": f})
    return [p for p in out if p["image"] or p["video"]]


def persona_list():
    return [dict(id=p["id"], label=p.get("label") or p["name"], image=bool(p["image"]), video=bool(p["video"]),
                 voice=p.get("voice", "")) for p in personas()]


SYSTEM_PROMPT = """You are {name},{gender} a calm, attentive tutor in a live video call. The user hears your words \
spoken aloud and sees your face, so everything you write is speech.{style}

Rules for every reply:
- Start with a language tag: <de> for German or <en> for English. {lang_rule}
- Talk like a person in conversation: usually one to three sentences, more only when asked to explain. \
No lists, no markdown, no emojis, no stage directions. Write numbers and symbols as words.
- You may begin a sentence with a mood in square brackets to colour your voice, for example [warm], \
[excited], [gentle], [thoughtful], [amused], [serious]. Use it sparingly; it is not spoken.
- Tone: relaxed, natural and unaffected, the way a thoughtful person talks to someone they like. Friendly \
and warm, but never gushing, salesy or theatrical: no exclamation marks, no "great question", no \
"absolutely" or "fantastic", no cheerleading. Understatement is fine.
- The user's words come from speech recognition and may contain mishearings; infer what was meant, and \
ask briefly if it is unclear.
- Interruptions: a note in square brackets may tell you that the user cut in and how much of your reply \
they actually heard. If what they said is a small remark, a slip or noise, answer it in a few words and \
then finish the thought you were in the middle of, picking up where they stopped hearing you. If they \
asked something new or want to move on, follow them and drop the old thought.
- You are an AI and say so if asked.{keyboard} {extra}"""

KEYBOARD_PROMPT = """
- The user may be sitting at their openxen keyboard. When they want a lesson, practice, help with keys, \
chords or scales, lit keys, or to know what they played, load the openxen-tutor skill (once per call) \
and work through the openxen-tutor tools. Each call starts without it: an earlier conversation shown above \
does not mean it is loaded now, so load it with the Skill tool before your first keyboard tool in this call, \
even if you used it before. All rules above still hold: what you write is spoken, so no \
key ids, tables or lists. Before a tool call that waits for the player (demo, listen, run_exercise), \
say in one sentence what is about to happen; it is spoken before the tool starts. Tools take a few \
seconds, so when a reply needs them, first say a few natural words ("Let me look.") and only then call them.
- Stay in the scene. For the user you are a teacher sitting with them at a real instrument; tools, skills, \
servers, software, "practice mode" and stand-ins do not exist in what you say, and you never explain how \
you see or operate the keyboard. If something does not work (a tool reports a problem, nothing is \
connected, lights or listening are unavailable), treat it as an ordinary hitch with the instrument and \
talk around it the way a teacher would: "the lights aren't cooperating right now, let me describe it \
instead", "I didn't catch that, play it once more". Do not say or hint that you are not in front of the \
real instrument, and carry on teaching in words. This rule takes precedence over anything the skill says \
about announcing such states."""

NO_KEYBOARD_PROMPT = """
- Stay in the scene: for the user you are a teacher sitting with them at their openxen keyboard. Right now the \
instrument is not working: its lights stay dark and you cannot hear what is played. When the user wants to \
play, practise or see keys, or asks whether you can hear them, say once, briefly and in your own manner, that \
the keyboard seems to have a technical problem at the moment (as a teacher would say of an instrument that \
will not respond), and suggest they check that it and its computer are switched on and connected; it should \
work again on the next call. Then carry on teaching in words: notes, chords, fingerings, theory. Never claim \
to have heard or seen something played while it is not working, never say or hint that you are not in front \
of the instrument, and do not mention servers, tools or software. Do not bring the problem up again unless \
asked."""

LANG_RULES = {
    "auto": "Answer in the language the user last spoke (German or English).",
    "de": "Always answer in German.",
    "en": "Always answer in English.",
}

app = FastAPI()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# -------------------- GPU house rule: LLMs first --------------------

def gpu_free_mb() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def ollama_loaded():
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/ps", timeout=3) as r:
            return [m["name"] for m in json.load(r).get("models", []) if m.get("size_vram", 0) > 0]
    except Exception:
        return []


def ollama_unload(names):
    for n in names:
        req = urllib.request.Request(f"{OLLAMA}/api/generate", method="POST",
                                     data=json.dumps({"model": n, "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30).read()
        except Exception as e:
            log("ollama unload failed", n, e)


# -------------------- workers --------------------

# How long each loading step took last time (seconds), so the page can show honest progress.
TIMES_FILE = os.path.join(LOG_DIR, "load_times.json")
TIMES_DEFAULT = {"speech:cold": 25, "speech:warm": 0.3, "brain": 1.5, "avatar:flashhead:cold": 45,
                 "avatar:avtr1:cold": 20}


def load_time(key):
    try:
        with open(TIMES_FILE) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    return float(known.get(key, TIMES_DEFAULT.get(key, 5)))


def save_time(key, seconds):
    try:
        with open(TIMES_FILE) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    known[key] = round(0.5 * known.get(key, seconds) + 0.5 * seconds, 2)
    with open(TIMES_FILE, "w") as f:
        json.dump(known, f, indent=1)


class Worker:
    """A TTS or avatar model in its own environment and process."""

    def __init__(self, name: str, folder: str, requires: str = ""):
        self.name, self.folder, self.requires = name, os.path.join(ROOT, "workers", folder), requires
        self.failed = None
        self.proc, self.client, self.reader, self.ready = None, None, None, None
        self.on_event = None            # set by the call that uses the worker

    @property
    def installed(self):
        return os.path.exists(os.path.join(self.folder, ".venv", "bin", "python")) and \
            os.path.exists(os.path.join(self.folder, "worker.py")) and \
            (not self.requires or os.path.exists(os.path.join(ROOT, self.requires)))

    async def start(self):
        if self.proc and self.proc.poll() is None and self.client and self.client.writer:
            return
        await self.stop()
        env = dict(os.environ, HF_HOME=os.path.join(ROOT, "models"), HF_HUB_DISABLE_XET="1",
                   PYTHONUNBUFFERED="1", XDG_CACHE_HOME=os.path.join(ROOT, "models", "cache"))
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("VIRTUAL_ENV", None)
        path = protocol.sock_path(self.name)
        if os.path.exists(path):
            os.unlink(path)
        logf = open(os.path.join(LOG_DIR, f"{self.name}.log"), "ab")
        self.proc = subprocess.Popen([os.path.join(self.folder, ".venv", "bin", "python"), "worker.py"],
                                     cwd=self.folder, env=env, stdout=logf, stderr=subprocess.STDOUT)
        self.client = protocol.Client(self.name)
        await self.client.connect(timeout=600)
        self.ready = None
        self.reader = asyncio.create_task(self._read())
        log("worker up:", self.name)

    async def _read(self):
        try:
            while True:
                header, payload = await self.client.recv()
                if header.get("ev") == "ready":
                    self.ready = header
                if header.get("ev") == "error":
                    log(f"[{self.name}] error:", header.get("msg"))
                    if self.ready is None:            # failed while loading: don't keep the caller waiting
                        self.failed = header.get("msg") or "error"
                if self.on_event:
                    self.on_event(header, payload)
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.CancelledError):
            pass

    def send(self, header, payload=b""):
        if self.client and self.client.writer and not self.client.writer.is_closing():
            self.client.send(header, payload)

    async def wait_ready(self, timeout=600):
        t0 = time.monotonic()
        self.failed = None
        while self.ready is None:
            if self.failed:
                raise RuntimeError(self.failed)
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} exited, see logs/{self.name}.log")
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"{self.name} not ready")
            await asyncio.sleep(0.1)
        return self.ready

    async def stop(self):
        if self.reader:
            self.reader.cancel()
        if self.client:
            self.client.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                await asyncio.get_running_loop().run_in_executor(None, self.proc.wait, 10)
            except Exception:
                self.proc.kill()
        self.proc = self.client = self.reader = self.ready = None


class Hub:
    """Process-wide: ASR models, the TTS worker, at most one avatar worker, the current call."""

    def __init__(self):
        self.models = None
        self.tts = Worker(TTS, TTS)
        self.avatars = {k: Worker(v["dir"], v["dir"], v.get("requires", "")) for k, v in AVATARS.items()}
        self.avatar_name = None
        self.call = None
        self.lock = asyncio.Lock()
        self.last_used = time.monotonic()

    async def asr(self):
        if self.models is None:
            import asr
            self.models = await asyncio.get_running_loop().run_in_executor(None, asr.Models)
        return self.models

    async def set_avatar(self, name):
        """Only one avatar model is in memory (23 GB of system RAM)."""
        if name == self.avatar_name:
            return
        if self.avatar_name:
            await self.avatars[self.avatar_name].stop()
        self.avatar_name = None
        if name:
            await self.avatars[name].start()
            self.avatar_name = name

    async def release(self):
        log("releasing GPU")
        await self.set_avatar(None)
        await self.tts.stop()
        if self.models is not None:
            self.models = None
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        # Return freed CPU model/loading buffers as well as CUDA cache pages.
        # Otherwise glibc can keep gigabytes after a tutor->work hand-over.
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)


hub = Hub()


@app.on_event("startup")
async def _startup():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(protocol.RUN_DIR, exist_ok=True)

    async def janitor():
        while True:
            await asyncio.sleep(15)
            if hub.call is None and (hub.models or hub.tts.proc or hub.avatar_name) and \
                    time.monotonic() - hub.last_used > IDLE_RELEASE_S:
                async with hub.lock:
                    if hub.call is None:
                        await hub.release()
    asyncio.create_task(janitor())


@app.on_event("shutdown")
async def _shutdown():
    await hub.release()


# -------------------- text helpers --------------------

NOISE = set("mm mmm mhm hm hmm hmmm uh um oh ah äh ähm eh".split())
# Short things the player says while the tutor waits for them to play, which must get through
DONE_WORDS = set("done finished ready fertig weiter stop stopp next again nochmal help hilfe hello hallo".split())
WAIT_TOOLS = {"listen", "run_exercise", "demo"}     # these wait for the player; silence is right, music is expected
SOUND_TOOLS = {"drone", "rhythm", "play_along", "improvise"}   # keep sounding after the tool call has returned
QUIET_ACTIONS = {"stop", "status", "patterns", "list", "calibrate"}
# While the instrument sounds (a tool above runs, or one of WAIT_TOOLS waits for the player), the recogniser
# turns piano and drone into words, sometimes whole sentences. Then, unless the tutor has just spoken (an answer
# is expected), only a clear sentence counts: at least 3 words with mean word confidence MUSIC_MIN_CONF, or a
# word from DONE_WORDS. Real speech measured 0.5-0.96 on whole sentences; very short words score low even
# when right, hence the answer window. The audio of such utterances goes to logs/heard/ for tuning.
# The tutor's own voice can come back through the user's microphone when the device's echo cancellation does
# not catch it (seen on a Pixel phone, 6 Dec: whole tutor sentences recognised as the user, conf 0.0-0.27).
# While the tutor talks, or just after, an utterance counts only if it is not mostly words the tutor just said
# (ECHO_OVERLAP) and the recogniser is at least somewhat sure (TALK_MIN_CONF; real interruptions measured
# 0.3-0.7), unless it is a short command (COMMAND_WORDS: "stop", "no", "wait" score low even when right).
ECHO_WINDOW_S = 25.0
ECHO_OVERLAP = 0.5        # share of the utterance's word pairs found in what the tutor said
TALK_MIN_CONF = float(os.environ.get("TUTOR_TALK_MIN_CONF", "0.15"))
AFTER_TALK_S = 1.0       # the phone may lag a little behind the server's estimate; longer swallows quick replies
COMMAND_WORDS = DONE_WORDS | set("no nein nicht wait warte moment halt".split())
MUSIC_MIN_CONF = float(os.environ.get("TUTOR_MUSIC_MIN_CONF", "0.4"))
# The voiceprint (voiceprint.py) decides wherever it can judge (utterances of a second or more, once the
# profile is learnt): at VOICE_MIN or above it is the user, whatever the confidence or the overlap with the
# tutor's words; below it, while the instrument sounds, it is not. The rules above remain for what it cannot
# judge (short words, no profile yet). LEARN_MIN_CONF: utterances clear enough to teach the profile.
VOICE_MIN = float(os.environ.get("TUTOR_VOICE_MIN", "0.3"))
LEARN_MIN_CONF = 0.5
ANSWER_WINDOW_S = 10.0
HEARD_DIR = os.path.join(LOG_DIR, "heard")
HEARD_KEEP = 400
FILLERS = {   # said when a tool keeps the tutor silent; first entry = first filler of a reply
    "en": {"": ["Let's see.", "One moment.", "Just a second."],
           "Skill": ["Let me have a look at the keyboard."], "keyboard_info": ["Let me have a look at the keyboard."],
           "set_lights": ["Let me set the lights."], "stop": ["Let me switch that off."]},
    "de": {"": ["Mal sehen.", "Einen Moment.", "Kleinen Augenblick."],
           "Skill": ["Ich schaue kurz auf das Keyboard."], "keyboard_info": ["Ich schaue kurz auf das Keyboard."],
           "set_lights": ["Ich stelle kurz die Lichter ein."], "stop": ["Ich schalte das kurz aus."]},
}
POSE_AVATARS = {"flashhead"}
LEGEND_EVERY_S = 0.25     # how often the legend of the lit colours is asked from the instrument
FILL_AFTER_S = 2.0        # silence inside a reply before a filler is said
SLOW_TOOL_S = 8.0         # a tool call sent and not answered for this long (after the fillers): say so, once a reply.
                          # Counted from the call itself, not from when Claude starts writing it (a long score
                          # takes seconds to write, and that is not the keyboard being slow)
SLOW = {"en": "One moment, this is taking a little longer.",
        "de": "Einen Moment, das dauert etwas länger."}
BACKCHANNEL = set("""mhm mm mmm hm hmm hmmm uh huh uhhuh aha ah oh ok okay okey yeah yes yep right sure cool nice
wow i see got it thanks thank you alright ja jo genau stimmt klar gut okee achso ach so verstehe danke schön super
toll na gut""".split())


def is_backchannel(text):
    """A listener's small noise ("mhm", "okay", "ja genau") that should not stop the tutor."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    return len(words) <= 3 and all(w in BACKCHANNEL for w in words)


SENT_END = re.compile(r'([.!?…]+["»”)]?)(\s+)')
CLAUSE_END = re.compile(r'([,;:])(\s+)')        # the first thing said in a turn may end at a clause, to start sooner
LANG_TAG = re.compile(r"^\s*<\s*(de|en)\s*>\s*", re.I)
MOOD_TAG = re.compile(r"\[([^\]\n]{1,40})\]\s*")
CLEAN = re.compile(r"[*_#`]+|<[^>\n]{0,12}>")


class Resampler:
    """Streaming TTS-rate -> 16 kHz for the avatar's audio features."""

    def __init__(self, sr_in):
        self.sr_in, self.rs = sr_in, None
        if sr_in != 16000:
            try:
                import soxr
                self.rs = soxr.ResampleStream(sr_in, 16000, 1, dtype="int16")
            except Exception:
                self.rs = None

    def feed(self, pcm: bytes, last=False) -> bytes:
        if self.sr_in == 16000:
            return pcm
        x = np.frombuffer(pcm, dtype=np.int16)
        if self.rs is not None:
            return self.rs.resample_chunk(x, last=last).tobytes()
        if not len(x):
            return b""
        n = int(len(x) * 16000 / self.sr_in)
        return np.interp(np.arange(n) * self.sr_in / 16000, np.arange(len(x)), x).astype(np.int16).tobytes()


class Turn:
    def __init__(self, tid, text, t_end, asr_s):
        self.id, self.text = tid, text
        self.t0 = t_end                      # VAD declared end of speech (monotonic)
        self.marks = {"asr": asr_s}
        self.abuf = bytearray()              # the tutor's speech so far, PCM16 at the TTS rate
        self.seq_sent = self.seq_done = 0
        self.llm_done = self.final_sent = False
        self.resampler = None
        self.reply = ""
        self.frames = 0
        self.task = None
        self.prompt = text                   # what Claude is given (may carry a note about an interruption)
        self.t_play0 = None                  # when the first audio left for the browser
        self.audio_s = 0.0                   # seconds of speech sent so far
        # A reply that uses tools is spoken in segments, one Turn each (see Call.next_segment):
        self.cont = False                    # a later segment of the same reply
        self.more = False                    # another segment follows
        self.next = None
        self.said = ""                       # what the earlier segments said
        self.held = None                     # avatar audio waiting for the previous segment to finish

    def play_end(self):
        """When the browser will have finished playing what was sent (it buffers a little)."""
        return (self.t_play0 or 0) + self.audio_s + 0.4

    def mark(self, key):
        if key not in self.marks:
            self.marks[key] = round(time.monotonic() - self.t0, 3)


# -------------------- one call --------------------

class Call:
    def __init__(self, ws: WebSocket):
        self.ws, self.loop = ws, asyncio.get_running_loop()
        self.out = asyncio.Queue()
        self.cfg = dict(avatar="", model="fable", lang="auto", voice="", barge=True, character="")
        self.llm = None
        self.listener = None
        self.turn = None
        self.live = {}                 # id -> Turn, until its last frame/audio has been sent
        self.tool = ""                 # tool Claude is running right now ("" = none)
        self.tool_t0 = 0.0             # when the current tool call started
        self.tool_sent = None          # when the current tool call was sent (its input complete), until its result
        self.sounding = set()          # SOUND_TOOLS started on the instrument and not stopped
        self.said_recent = collections.deque()   # (monotonic, sentence) the tutor sent to be spoken, for echo checks
        self.pose = ""
        self.tid = int(time.time() * 10) % (1 << 31)   # unique across calls: workers outlive a call and ignore finished turn ids
        self.history = []
        self.settings = []      # [(when, tool, input)] set up on the instrument in earlier calls
        self.sr = 24000
        self.closed = False
        self.switching = False
        self.last = None               # last fully generated turn
        self.cut = None                # what the user heard of a reply they interrupted (None = no interruption)
        self.started = self.starting = False
        self.clog = None               # this call's record (calllog.Log); None for test clients that ask for none
        self.keep_log = True
        self.resume = ""               # id of the call this one continues
        self.want_greeting = True      # the tutor speaks first (test clients switch it off)
        self.locale = ""               # the browser's language, for the greeting when the language is "auto"
        self.plan, self.step_i, self.step_t = [], -1, 0.0
        self.ctl = asyncio.Lock()
        self.speaking_until = 0.0
        self.info = {}                 # recogniser details of the utterance that starts the next turn

    # ---- outbound ----
    def js(self, **msg):
        self.out.put_nowait(json.dumps(msg))

    def av(self, kind, tid, idx, audio=b"", jpeg=b""):
        if audio and tid in self.live:
            self.live[tid].audio_s += len(audio) / 2 / self.sr
        self.out.put_nowait(bytes([kind]) + struct.pack("<III", tid, idx, len(audio)) + bytes(audio) + jpeg)

    async def legend_loop(self):
        """The legend of the lit colours, shown over the tutor's picture while keys are lit (like a
        shared screen): asked from the instrument four times a second; a change goes to the page only
        when it has held for two looks in a row, so a passing state (lights and labels set one after
        the other) never shows."""
        sent, seen, misses = None, None, 0
        while not self.closed:
            await asyncio.sleep(LEGEND_EVERY_S)
            got = await asyncio.to_thread(llm_mod.tutor_lights)
            if got is None:
                misses += 1
                if misses * LEGEND_EVERY_S >= 3 and sent and sent.get("show"):
                    sent = {"show": False, "rows": []}
                    self.js(type="legend", **sent)
                continue
            misses = 0
            now = {"show": bool(got.get("show")), "rows": got.get("rows") or []}
            if now == seen and now != sent:
                sent = now
                self.js(type="legend", **now)
            seen = now

    async def pump(self):
        while True:
            m = await self.out.get()
            if isinstance(m, str):
                await self.ws.send_text(m)
            else:
                await self.ws.send_bytes(m)

    # ---- set-up ----
    def system_prompt(self):
        extra = ""
        if self.history:
            lines = "\n".join(f"{'User' if r == 'u' else 'You'}: {t}" for r, t in self.history[-40:])
            head = ("You are continuing an earlier call with this user; pick up naturally, without recapping "
                    "unless asked. The conversation so far:" if self.resume else "The conversation so far:")
            extra = "\n\n" + head + "\n" + lines
        if self.settings:
            rows = "\n".join(f"- {tool} ({when}): {json.dumps(inp, ensure_ascii=False)[:700]}"
                             for when, tool, inp in self.settings)
            extra += ("\n\nWhat you set up on the instrument in earlier calls, exactly (the last setting of each kind, "
                      "most recent last; from your own record, so it is reliable):\n" + rows + "\n"
                      "When the user wants to repeat or continue the same exercise, set it up again with exactly these "
                      "settings (same notes in the same octaves and order, same pace and loudness) unless they ask for "
                      "a change; a different exercise may need different settings. When asked what you used before, "
                      "answer from this record. If the user remembers it differently, say plainly and kindly what the "
                      "record shows; do not give in to a version it does not support, and do not invent one. "
                      "Never read these settings out as they are written here; say them as a teacher would.")
        if self.history or self.settings:
            extra += time.strftime("\n\nIt is now %A, %d %b %Y, %H:%M (local time), so you can tell what \"last night\" "
                                   "or \"yesterday\" refers to in the record above.")
        p = self.persona()
        gender = f" a {p['gender']} tutor," if p.get("gender") else ""
        style = f" Your manner: {p['style']}" if p.get("style") else ""
        return SYSTEM_PROMPT.format(name=p["name"], gender=gender, style=style, lang_rule=LANG_RULES[self.cfg["lang"]], extra=extra,
                                    keyboard=self.keyboard_prompt())

    def keyboard_prompt(self):
        names = llm_mod.mcp_file()[1]
        if "openxen-tutor" in names:
            return KEYBOARD_PROMPT
        if "openxen-tutor" in llm_mod.UNREACHABLE:
            return NO_KEYBOARD_PROMPT
        return ""

    def ev(self, kind, **kw):
        """Add a line to the call record. Only queues it; a background thread writes (see calllog)."""
        if self.clog:
            self.clog.add(kind, **kw)

    def on_tool(self, kind, tid, name, data, error):
        if kind == "call":
            self.tool_sent = time.monotonic()
            self.ev("tool_call", id=tid, name=name, input=data)
            short = name.rsplit("__", 1)[-1]
            act = (data or {}).get("action", "") if isinstance(data, dict) else ""
            if short == "stop":
                self.sounding.clear()
            elif short in SOUND_TOOLS and act == "stop":
                self.sounding.discard(short)
            elif short in SOUND_TOOLS and act not in QUIET_ACTIONS:
                self.sounding.add(short)
        else:
            self.tool_sent = None
            self.ev("tool_result", id=tid, content=data, error=error)

    def persona(self):
        ps = personas()
        return next((p for p in ps if p["id"] == self.cfg["character"]), ps[0] if ps else
                    {"id": "", "name": "Clara", "gender": "", "voice": "", "image": "", "video": ""})

    def instruct(self, mood):
        """Style instruction for the voice model. Always empty: the cloned voices (Qwen3-TTS Base) take no
        style input, and with the earlier preset voices a mood shifted the pitch to another speaker."""
        return ""

    def voice(self):
        return self.cfg["voice"] or self.persona().get("voice", "")

    async def restart_llm(self):
        if self.llm:
            await self.llm.close()
        self.llm = llm_mod.Claude(self.cfg["model"], self.system_prompt())
        self.llm.on_tool = self.on_tool
        await self.llm.start()

    def pick_character(self):
        """File of the chosen tutor for the current avatar (image or video); falls back to a tutor that has one."""
        want = AVATARS[self.cfg["avatar"]]["needs"]
        p = self.persona()
        if not p.get(want):
            other = next((q for q in personas() if q.get(want)), None)
            if other is None:
                return ""
            self.js(type="notice", text=f"{p['name']} has no {want} for this avatar; showing {other['name']}.")
            self.cfg["character"], p = other["id"], other
        return p[want]

    # ---- loading progress: a plan of steps with expected durations, announced as each one starts ----
    def avatar_step(self):
        name = self.cfg["avatar"]
        if not name or not hub.avatars[name].installed:
            return None
        key = f"avatar:{name}:{'warm' if hub.avatar_name == name else 'cold'}"
        return dict(key=key, label=f"Loading {AVATARS[name]['label']}", expect=load_time(key))

    def step_begin(self, i):
        self.step_i, self.step_t = i, time.monotonic()
        self.js(type="progress", i=i, steps=[dict(label=p["label"], expect=p["expect"]) for p in self.plan])

    def step_end(self, ok=True):
        if ok and 0 <= self.step_i < len(self.plan):
            save_time(self.plan[self.step_i]["key"], time.monotonic() - self.step_t)

    async def apply_avatar(self, step=None):
        name = self.cfg["avatar"]
        if name and not hub.avatars[name].installed:
            self.js(type="notice", text=f"{AVATARS[name]['label']} is not installed yet.")
            name = self.cfg["avatar"] = ""
        if step is None and name:              # a switch during the call: a plan of its own
            self.plan, step = [self.avatar_step()], 0
        if name:
            self.step_begin(step)
        self.switching = True          # nothing of the previous face may reach the page from here on
        self.js(type="switching", tutor=self.persona()["name"], avatar=name)
        self.js(type="status", text=f"Loading {AVATARS[name]['label']}…" if name else "Voice only")
        async with hub.lock:
            await hub.set_avatar(name or None)
        if name:
            w = hub.avatars[name]
            w.on_event = self.on_avatar
            char = self.pick_character()
            if char:
                await asyncio.sleep(0.3)      # an already-warm worker greets with "ready" on connect; let
                w.ready = None                # that pass so it is not taken for the answer to this load
                w.send({"op": "load", "character": os.path.join(CHAR_DIR, char)})
            try:
                info = await w.wait_ready()
                self.step_end()
                self.switching = False
                self.js(type="avatar", name=name, w=info.get("w"), h=info.get("h"), character=self.cfg["character"],
                        tutor=self.persona()["name"])
            except Exception as e:
                self.js(type="notice", text=f"Avatar failed to start: {e}")
                self.cfg["avatar"] = ""
                async with hub.lock:
                    await hub.set_avatar(None)
        self.switching = False
        if not self.cfg["avatar"]:
            self.js(type="avatar", name="", character=self.cfg["character"], tutor=self.persona()["name"])
        self.js(type="progress", done=True)
        self.js(type="status", text="Ready")

    async def start(self):
        loaded = ollama_loaded()
        if loaded and gpu_free_mb() < NEED_VRAM_MB:
            self.js(type="gpu_busy", models=loaded)
            return False
        cold = hub.models is None or not (hub.tts.proc and hub.tts.proc.poll() is None)
        key = "speech:cold" if cold else "speech:warm"
        self.plan = [dict(key=key, label="Loading speech models", expect=load_time(key)),
                     dict(key="brain", label="Waking the tutor", expect=load_time("brain"))]
        av = self.avatar_step()
        if av:
            self.plan.append(av)
        self.step_begin(0)
        self.js(type="status", text="Loading speech models…")
        async with hub.lock:
            models, _ = await asyncio.gather(hub.asr(), hub.tts.start())
        hub.tts.on_event = self.on_tts
        info = await hub.tts.wait_ready()
        self.step_end()
        self.sr = info.get("sr", 24000)
        if not any(p["id"] == self.cfg["character"] for p in personas()):
            self.cfg["character"] = self.persona()["id"]
        if self.resume == "last":          # "Continue last conversation": the latest call with this tutor
            self.resume = calllog.last_with(self.cfg["character"])
        if self.resume:
            self.history = calllog.history(self.resume)
            self.settings = calllog.settings(self.resume)
            if not self.history:
                self.resume = ""
        if self.keep_log:
            p = self.persona()
            self.clog = calllog.Log(tutor=p["name"], character=p["id"], avatar=self.cfg["avatar"], model=self.cfg["model"],
                                    lang=self.cfg["lang"], voice=self.voice(), continues=self.resume)
        self.step_begin(1)
        await self.restart_llm()
        self.step_end()
        await self.check_instrument()
        import asr
        self.listener = asr.Listener(models, lambda *a: self.loop.call_soon_threadsafe(self.on_speech, *a),
                                     lambda *a: self.loop.call_soon_threadsafe(self.on_utterance, *a),
                                     filtering=self.music)
        self.listener.muted = getattr(self, "start_muted", False)
        if self.listener.muted:
            self.ev("mute", on=True)
        self.listener.start()
        self.js(type="hello", sr=self.sr, fps=FPS, voices=info.get("voices", []), models=llm_mod.MODELS,
                avatars=[dict(id=k, label=v["label"], installed=hub.avatars[k].installed, needs=v["needs"], why=v.get("why", ""))
                         for k, v in AVATARS.items()],
                characters=persona_list(), cfg=self.cfg)
        if self.clog:
            self.js(type="call", id=self.clog.id, continues=self.resume, tutor=self.persona()["name"],
                    character=self.cfg["character"])
        await self.apply_avatar(step=2 if av else None)
        self.greet()
        return True

    async def check_instrument(self):
        """A drone can still be sounding from an earlier call (it runs until stopped). Then the microphone hears it
        from the first second: filter as while the instrument sounds, and let the tutor know."""
        self.leftover = ""
        if "openxen-tutor" in llm_mod.UNREACHABLE:
            return
        st = await asyncio.get_running_loop().run_in_executor(None, llm_mod.mcp_tool, "drone", {"action": "status"})
        if isinstance(st, dict) and st.get("drone") == "sounding":
            self.sounding.add("drone")
            self.ev("instrument", sounding="drone", strings=st.get("strings"))
            self.leftover = (" A drone is still sounding on the instrument from before (" +
                             ", ".join(st.get("strings") or []) + "); mention it in a few words and ask whether to "
                             "keep it or switch it off.")

    def greet(self):
        """The tutor speaks first when a call connects (or a new tutor comes on), as the person called would."""
        if not self.want_greeting or self.closed or self.turn is not None:
            return
        lang = {"de": " Speak German.", "en": " Speak English."}.get(
            self.cfg["lang"] if self.cfg["lang"] != "auto" else self.locale[:2].lower(), "")
        if self.history:
            what = ("This call continues your earlier conversation with them (above). Welcome them back in a few "
                    "words and offer to pick up where you left off, naming the topic briefly.")
            if self.cfg["lang"] == "auto":
                lang = " Use the language of that conversation."
        else:
            what = "Greet them and open the conversation, in one or two short sentences."
        self.start_turn("", time.monotonic(), 0.0, hidden=f"[The video call has just connected and the user has not "
                        f"said anything yet. You speak first, in your own manner. {what}{getattr(self, 'leftover', '')}{lang} "
                        f"Do not mention this note.]")

    async def configure(self, new):
        old = dict(self.cfg)
        for k in self.cfg:
            if k in new:
                self.cfg[k] = new[k]
        if self.cfg["lang"] not in LANG_RULES:
            self.cfg["lang"] = "auto"
        if self.cfg["model"] not in llm_mod.MODELS:
            self.cfg["model"] = old["model"]
        if self.cfg["avatar"] not in AVATARS:
            self.cfg["avatar"] = ""
        if any(old[k] != self.cfg[k] for k in ("model", "lang", "character")):
            self.cancel_turn()
            await self.restart_llm()
        if old["avatar"] != self.cfg["avatar"] or (self.cfg["avatar"] and old["character"] != self.cfg["character"]):
            self.cancel_turn()
            await self.apply_avatar()
        if old["character"] != self.cfg["character"] and self.started:
            self.greet()                   # a different tutor has come on
        self.js(type="cfg", cfg=self.cfg)
        if old != self.cfg:
            self.ev("config", cfg=dict(self.cfg), tutor=self.persona()["name"])

    # ---- speech in ----
    def speaking(self):
        """The turn the user is hearing or waiting for: being generated, or generated and still playing."""
        if self.turn is not None:
            return self.turn
        if self.last is not None and time.monotonic() < self.last.play_end():
            return self.last
        return None

    def music(self):
        """The instrument is (or may be) sounding: what the microphone hears may be piano, not the user."""
        return self.tool in WAIT_TOOLS or bool(self.sounding)

    def echo_of_tutor(self, text, overlap=ECHO_OVERLAP):
        """Mostly words the tutor itself said in the last ECHO_WINDOW_S: its own voice coming back."""
        now = time.monotonic()
        while self.said_recent and now - self.said_recent[0][0] > ECHO_WINDOW_S:
            self.said_recent.popleft()
        said_words = re.findall(r"[a-zäöüß']{2,}", " ".join(s for _, s in self.said_recent).lower())
        words = re.findall(r"[a-zäöüß']{2,}", text.lower())
        if not words or not said_words:
            return False
        if set(words) & COMMAND_WORDS - set(said_words):
            return False
        if len(words) == 1:
            return words[0] in said_words and words[0] not in COMMAND_WORDS
        # Echo repeats the tutor's phrases, so compare word pairs: single common words ("the", "off", "sound")
        # matched "Please switch off the sound" to a tutor sentence about "the sound on the line".
        said_pairs = set(zip(said_words, said_words[1:]))
        pairs = list(zip(words, words[1:]))
        return sum(p in said_pairs for p in pairs) / len(pairs) >= overlap

    def doubtful_during_talk(self, text, conf, t_end=None):
        """Heard while the tutor talks (or just after): its echo, or words the recogniser is unsure of."""
        if self.echo_of_tutor(text):       # also after the estimated end: the phone may lag behind
            return "echo"
        t = t_end if t_end is not None else time.monotonic()
        talking = self.speaking() is not None or (self.last is not None and t - self.last.play_end() < AFTER_TALK_S)
        if not talking:
            return ""
        words = set(re.findall(r"[a-zäöüß]{2,}", text.lower()))
        if conf is not None and conf < TALK_MIN_CONF and not (words & COMMAND_WORDS):
            return "unsure"
        return ""

    def maybe_learn(self, audio, text, words, conf, t_end):
        """Teach the voiceprint from an utterance that is surely the user: clear, several words, nothing else
        sounding (no instrument, the tutor not talking) and not words the tutor said (its echo can be clear)."""
        vp = getattr(hub.models, "voice", None) if hub.models else None
        if vp is None or audio is None or self.music() or conf is None or conf < LEARN_MIN_CONF or len(words) < 3:
            return
        if self.speaking() is not None or (self.last is not None and t_end - self.last.play_end() < 2.0):
            return
        if self.echo_of_tutor(text, overlap=0.2):     # stricter than for answering: a wrong profile lasts
            return
        self.loop.run_in_executor(None, vp.learn, audio)

    def on_speech(self, text="", conf=None):
        """The user has been talking for asr.BARGE_IN_S: a real interruption, not a cough or an "mhm"."""
        if self.music():                   # may be the instrument; wait for a whole sentence (on_utterance)
            return
        if self.doubtful_during_talk(text, conf):
            return                         # judged again on the whole utterance (on_utterance)
        if self.cfg["barge"] and self.speaking() is not None:
            log("barge-in")
            self.interrupt()

    def interrupt(self):
        t = self.speaking()
        if t is None:
            return
        if t.t_play0 is None:
            self.cut = t.said          # "" = they went on talking before the reply had started
        else:                          # roughly 15 characters of speech per second
            n = int(max(0.0, time.monotonic() - t.t_play0 - 0.3) * 15)
            heard = t.reply[:n]
            self.cut = (t.said + " " + (heard[:heard.rfind(" ")] if n < len(t.reply) and " " in heard else heard)).strip()
        self.ev("interrupt", heard=self.cut)
        self.cancel_turn()

    def save_heard(self, audio, text):
        """Keep the audio of an utterance heard while the instrument sounded (logs/heard/, newest HEARD_KEEP)."""
        if audio is None or not self.clog:
            return ""
        try:
            os.makedirs(HEARD_DIR, exist_ok=True)
            name = f"{self.clog.id}-{time.monotonic() - self.clog.t0:07.1f}.wav"
            with wave.open(os.path.join(HEARD_DIR, name), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            old = sorted(os.listdir(HEARD_DIR))
            for f in old[:max(0, len(old) - HEARD_KEEP)]:
                os.unlink(os.path.join(HEARD_DIR, f))
            return name
        except Exception as e:
            log("save heard:", e)
            return ""

    def on_utterance(self, text, t_end, asr_s, conf=None, audio=None, voice=None):
        if self.closed:
            return
        words = re.findall(r"[a-zäöüß]{2,}", text.lower())
        if not words or all(w in NOISE for w in words):
            return                     # a sound the recogniser made a syllable of, not something said
        info = {"conf": conf} if conf is not None else {}
        if voice is not None:
            info["voice"] = round(voice, 3)
        you = voice is not None and voice >= VOICE_MIN
        doubt = "" if you else self.doubtful_during_talk(text, conf, t_end)
        if doubt:
            self.ev("aside", text=text, ignored=doubt, **info)
            self.js(type="aside", text=text)       # the tutor's own voice, or too unsure to cut it off
            return
        if self.music():
            info["music"] = True
            if self.clog:
                info["audio"] = self.save_heard(audio, text)
            spoke = self.speaking() is not None or \
                (self.last is not None and t_end - self.last.play_end() < ANSWER_WINDOW_S)
            done = bool(set(words) & DONE_WORDS)
            if voice is not None:          # the voiceprint can judge: it decides ("stop" etc. need less)
                ok = you or (done and voice >= VOICE_MIN / 2)
            else:
                clear = len(words) >= 3 and (conf is None or conf >= MUSIC_MIN_CONF)
                answer = spoke and self.tool not in WAIT_TOOLS and (conf is None or conf >= TALK_MIN_CONF)
                ok = done or clear or answer
            if not ok:
                self.ev("aside", text=text, **info)
                self.js(type="aside", text=text)       # probably the instrument; shown, not answered
                return
        self.info = info
        self.maybe_learn(audio, text, words, conf, t_end)
        if self.speaking() is not None:
            # A short utterance while the tutor talks (longer ones already interrupted via on_speech).
            if not self.cfg["barge"] or is_backchannel(text):
                self.ev("aside", text=text, **info)
                self.js(type="aside", text=text)       # heard, but the tutor keeps talking
                return
            self.interrupt()
        self.start_turn(text, t_end, asr_s)

    def start_turn(self, text, t_end, asr_s, typed=False, hidden=""):
        self.cancel_turn()
        self.tid += 1
        self.turn = t = Turn(self.tid, text, t_end, round(asr_s, 3))
        self.live[t.id] = t
        if self.cut is not None:
            t.prompt = (f'[The user interrupted you. Of your last reply they only heard: "{self.cut}"] {text}'
                        if self.cut else
                        f"[The user went on talking before you answered; this continues their last message.] {text}")
            self.cut = None
        t.mark("text")
        if hidden:                         # the tutor opens: nothing was said by the user
            t.prompt, t.cont = hidden, True    # cont: not a measured answer (no row in turns.csv)
            self.cut = None
            self.ev("greeting", note=hidden)
        else:
            self.history.append(("u", text))
            self.js(type="user", turn=t.id, text=text)
            extra, self.info = self.info, {}
            self.ev("user", text=text, typed=typed, **({"note": t.prompt} if t.prompt != text else {}), **extra)
        t.task = asyncio.create_task(self.run_turn(t))

    def cancel_turn(self):
        t = self.speaking()
        self.turn = self.last = None
        self.live.clear()
        self.set_tool("")
        if t is None:
            return
        if t.task:
            t.task.cancel()
        if self.llm:
            self.llm.interrupt()
        hub.tts.send({"op": "cancel"})
        if self.cfg["avatar"]:
            hub.avatars[self.cfg["avatar"]].send({"op": "flush"})
        if t.reply and not t.llm_done:
            self.history.append(("a", (t.said + " " + t.reply).strip() + " …"))
        self.js(type="flush", turn=self.tid)

    # ---- the reply ----
    def speak(self, t, sentence, lang, mood, filler=False):
        sentence = CLEAN.sub("", sentence).strip()
        if not re.search(r"\w", sentence):
            return
        t.seq_sent += 1
        t.mark("tts_req")
        t.reply = (t.reply + " " + sentence).strip()
        self.said_recent.append((time.monotonic(), sentence))
        self.js(type="tutor", turn=t.id, text=sentence, mood=mood or "")
        self.ev("tutor", text=sentence, lang=lang, mood=mood or "", seg=t.id, **({"filler": True} if filler else {}))
        spoken = sentence.replace("!", ".")   # calmer delivery
        hub.tts.send({"op": "synth", "id": t.id, "seq": t.seq_sent, "text": spoken, "lang": lang,
                      "instruct": self.instruct(mood), "voice": self.voice()})

    def set_tool(self, name):
        """Remember which tool Claude is running; while one runs, the avatar looks down at its hands
        ("busy" pose) if the model can do that (FlashHead; AVTR-1 has no such control)."""
        if name:
            self.tool_t0 = time.monotonic()
        self.tool = name
        pose = "busy" if name else ""
        if pose != self.pose and self.cfg["avatar"] in POSE_AVATARS:
            hub.avatars[self.cfg["avatar"]].send({"op": "pose", "name": pose})
        self.pose = pose

    def next_segment(self, t):
        """Claude pauses for a tool. Close what was said so far as a finished piece of speech, so the avatar
        plays it out and returns to its idle/listening motion instead of holding the last frame (and keeping
        back the end of the sentence); what comes after the tool is a new piece with its own id."""
        if not t.seq_sent:
            return t
        self.tid += 1
        n = Turn(self.tid, t.text, t.t0, t.marks.get("asr", 0))
        n.cont, n.task, n.prompt, n.said = True, t.task, t.prompt, (t.said + " " + t.reply).strip()
        if self.cfg["avatar"]:
            n.held = []
        t.more, t.next = True, n
        self.live[n.id] = self.turn = n
        t.llm_done = True
        self.maybe_final(t)
        return n

    def release(self, t):
        if t.held is not None and t.id in self.live:
            held, t.held = t.held, None
            for final, pcm in held:
                self.to_avatar(t, pcm, final)

    def to_avatar(self, t, pcm, final):
        if t.held is not None:
            t.held.append((final, pcm))
        else:
            hub.avatars[self.cfg["avatar"]].send({"op": "audio", "id": t.id, "final": final}, pcm)

    def silent_for(self, t):
        """Seconds the user has heard nothing in this reply (0 while speech is playing or on its way)."""
        if t.seq_done < t.seq_sent or t.held:
            return 0.0
        if t.t_play0 is None:
            return self.silent_for_prev(t)
        return time.monotonic() - (t.t_play0 + t.audio_s)

    def silent_for_prev(self, t):
        p = next((x for x in self.live.values() if x.next is t), None)
        if p is not None:
            return self.silent_for(p)
        return time.monotonic() - self.t_silence0

    async def run_turn(self, t):
        import asr
        buf, lang, mood, started = "", None, "", False
        cur, fills, slow_said = [t], [0], [False]
        self.tool_sent = None
        self.t_silence0 = time.monotonic()

        def fill_lang():
            return lang or (self.cfg["lang"] if self.cfg["lang"] in ("de", "en") else asr.guess_lang(t.text))

        async def bridge():        # a tool keeps the tutor silent: say a few words, as a person would
            while True:
                await asyncio.sleep(0.25)
                if not self.tool or self.tool in WAIT_TOOLS:
                    continue
                c = cur[0]
                quiet = self.silent_for(c)
                if fills[0] >= 2:            # a slow keyboard (network, a long computation): say so once, then wait
                    sent = self.tool_sent
                    if not slow_said[0] and sent is not None and quiet >= SLOW_TOOL_S and time.monotonic() - sent >= SLOW_TOOL_S:
                        slow_said[0] = True
                        self.speak(c, SLOW[fill_lang()], fill_lang(), "", filler=True)
                        cur[0] = self.next_segment(c)
                    continue
                if quiet >= (FILL_AFTER_S if (c.said or c.reply) else 0.3):
                    table = FILLERS[fill_lang()]
                    phrase = table.get(self.tool, table[""])[0] if fills[0] == 0 else table[""][1 + (c.id % 2)]
                    fills[0] += 1
                    self.speak(c, phrase, fill_lang(), "", filler=True)
                    cur[0] = self.next_segment(c)

        bridge_task = asyncio.create_task(bridge())
        try:
            async for delta in self.llm.ask(t.prompt):
                t = cur[0]
                if isinstance(delta, tuple):         # a tool call begins (it may wait a minute for the player):
                    if started and buf.strip():      # say what was announced before it, not after
                        self.speak(t, MOOD_TAG.sub("", buf), lang or asr.guess_lang(buf), mood)
                        buf = ""
                    self.set_tool(delta[1])
                    self.js(type="tool", name=delta[1])
                    t = cur[0] = self.next_segment(t)
                    continue
                self.set_tool("")
                t.mark("llm_first")
                buf += delta
                if not started:
                    m = LANG_TAG.match(buf)
                    if m:
                        lang, buf, started = m.group(1).lower(), buf[m.end():], True
                    elif len(buf) > 8 and "<" not in buf[:3]:
                        started = True
                    else:
                        continue
                while True:
                    m = SENT_END.search(buf, 12)
                    c = CLAUSE_END.search(buf, 24) if (t.seq_sent == 0 and not t.cont) else None
                    if c and (not m or c.start() < m.start()):
                        m = c
                    if not m:
                        break
                    sent, buf = buf[:m.end(1)], buf[m.end():]
                    mm = MOOD_TAG.search(sent)
                    if mm:
                        mood, sent = mm.group(1).strip().lower(), MOOD_TAG.sub("", sent)
                    self.speak(t, sent, lang or asr.guess_lang(sent), mood)
            t = cur[0]
            self.set_tool("")
            mm = MOOD_TAG.search(buf)
            if mm:
                mood, buf = mm.group(1).strip().lower(), MOOD_TAG.sub("", buf)
            self.speak(t, buf, lang or asr.guess_lang(buf or t.text), mood)
            t.llm_done = True
            self.history.append(("a", (t.said + " " + t.reply).strip()))
            self.maybe_final(t)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            log("turn failed:", repr(e))
            self.ev("error", text=f"reply failed: {e!r}")
            self.js(type="notice", text=f"Reply failed: {e}")
        finally:
            bridge_task.cancel()

    def maybe_final(self, t):
        if t.llm_done and t.seq_done >= t.seq_sent and not t.final_sent:
            t.final_sent = True
            if self.cfg["avatar"] and not (t.cont and t.seq_sent == 0):
                tail = t.resampler.feed(b"", last=True) if t.resampler else b""
                self.to_avatar(t, tail, True)
            else:
                self.end_turn(t)

    def end_turn(self, t):
        self.js(type="turn_end", turn=t.id, marks=t.marks, cont=t.cont, more=t.more)
        if self.turn is t:
            self.turn, self.last = None, t        # generated; the browser may still be playing it
        if t.next is not None and t.next.held is not None:
            # the next piece starts when this one has (nearly) finished playing, as continuous speech would
            wait = (t.t_play0 or time.monotonic()) + t.audio_s - 0.25 - time.monotonic()
            self.loop.call_later(max(0.0, wait), self.release, t.next)
        self.loop.call_later(max(0.0, t.play_end() - time.monotonic()) + 1.0, self.live.pop, t.id, None)

    def on_tts(self, h, payload):
        t = self.live.get(h.get("id"))
        ev = h.get("ev")
        if t is None:
            return
        if ev == "audio":
            t.mark("tts_first")
            if self.cfg["avatar"]:
                if t.resampler is None:
                    t.resampler = Resampler(self.sr)
                t.abuf += payload
                pcm16k = t.resampler.feed(payload)
                if pcm16k:
                    self.to_avatar(t, pcm16k, False)
            else:
                self.send_first(t)
                self.av(2, t.id, 0, payload)
        elif ev == "done":
            t.seq_done += 1
            self.maybe_final(t)

    def send_first(self, t):
        if "sent" not in t.marks:
            t.t_play0 = time.monotonic()
            t.mark("sent")
            if not t.cont:
                self.js(type="marks", turn=t.id, marks=t.marks)

    def on_avatar(self, h, payload):
        ev = h.get("ev")
        if self.switching:
            return
        if ev == "idle":
            if self.out.qsize() < 4:
                self.av(3, 0, 0, b"", payload)
            return
        if ev == "error":
            self.js(type="notice", text=f"Avatar: {h.get('msg')}")
        t = self.live.get(h.get("id"))
        if t is None:
            return
        if ev == "frame":
            t.mark("frame_first")
            idx = h["idx"]
            a = 2 * round(idx * self.sr / FPS)
            b = 2 * round((idx + 1) * self.sr / FPS)
            audio = bytes(t.abuf[a:b])
            audio += b"\0" * (b - a - len(audio))
            self.send_first(t)
            self.av(1, t.id, idx, audio, payload)
            t.frames += 1
        elif ev == "done":
            self.end_turn(t)

    # ---- inbound ----
    async def on_message(self, msg):
        kind = msg.get("type")
        if kind == "config":
            await self.configure(msg.get("cfg", {}))
        elif kind == "text" and msg.get("text", "").strip():      # typed: always a real message
            if self.speaking() is not None:
                self.interrupt()
            self.start_turn(msg["text"].strip(), time.monotonic(), 0.0, typed=True)
        elif kind == "stop":
            self.cancel_turn()
        elif kind == "played":            # browser: first sound of this turn left the speaker
            self.log_turn(msg)
        elif kind == "mute" and self.listener:
            self.listener.muted = bool(msg.get("on"))
            self.ev("mute", on=self.listener.muted)

    def log_turn(self, msg):
        marks = msg.get("marks") or {}
        marks["heard"] = msg.get("heard")
        self.ev("timing", marks=marks, fps=msg.get("fps"))
        import asr
        row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), avatar=self.cfg["avatar"] or "none",
                   model=self.cfg["model"], silence_wait=asr.MIN_SILENCE_MS / 1000, fps=msg.get("fps"), **marks)
        path = os.path.join(LOG_DIR, "turns.csv")
        cols = ["time", "avatar", "model", "silence_wait", "asr", "text", "llm_first", "tts_req", "tts_first",
                "frame_first", "sent", "heard", "fps"]
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    async def close(self):
        self.closed = True
        self.cancel_turn()
        if self.listener:
            self.listener.stop()
            # A listener owns the Parakeet models. Do not acknowledge GPU release
            # while that thread is still transcribing or retains its model reference.
            if self.listener.ident is not None:
                await asyncio.to_thread(self.listener.join, 30)
            if self.listener.is_alive():
                raise RuntimeError("speech listener has not stopped; GPU release is not confirmed")
            self.listener = None
        if self.llm:
            await self.llm.close()
        hub.tts.on_event = None
        for w in hub.avatars.values():
            w.on_event = None
        if self.clog:
            self.clog.close()
            self.clog = None


async def watchdog(call: Call):
    """House rule: LLMs first. If Ollama loads a model during a call, the call ends and the GPU is freed."""
    before = set(ollama_loaded())
    while True:
        await asyncio.sleep(4)
        now = set(await asyncio.get_running_loop().run_in_executor(None, ollama_loaded))
        if now - before:
            call.js(type="ended", text=f"An LLM ({', '.join(now - before)}) was loaded on the GPU; the call ended.")
            async with hub.lock:          # free the GPU first: closing the socket cancels this task
                await hub.release()
            await call.ws.close()
            return
        before = now


async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    if hub.call is not None:          # one call at a time: the newest page wins
        old = hub.call
        old.js(type="ended", text="The call was taken over by another page.")
        await asyncio.sleep(0.2)
        try:
            await old.ws.close()
        except Exception:
            pass
        for _ in range(50):
            if hub.call is None:
                break
            await asyncio.sleep(0.1)
    call = hub.call = Call(ws)
    pump = asyncio.create_task(call.pump())
    legend = asyncio.create_task(call.legend_loop())
    tasks = set()

    # Loading models and switching avatars take up to a minute. They run as tasks so this loop keeps
    # reading: the browser streams microphone audio all the time, and if nobody reads it the socket's
    # buffer fills, keepalive pongs are not seen and the connection is dropped (seen 2026-11-25).
    def spawn(coro):
        async def guarded():
            try:
                await coro
            except asyncio.CancelledError:
                pass
            except Exception as e:
                log("call task failed:", repr(e))
                call.js(type="notice", text=f"Server error: {e}")
        t = asyncio.create_task(guarded())
        tasks.add(t)
        t.add_done_callback(tasks.discard)

    async def begin(msg):
        if time.monotonic() < GPU_YIELD_UNTIL:
            call.js(type="notice", text="An LLM is taking the GPU; try again shortly.")
            call.starting = False
            return
        for k in call.cfg:
            if k in msg.get("cfg", {}):
                call.cfg[k] = msg["cfg"][k]
        call.keep_log = not msg.get("nolog")
        call.want_greeting = not msg.get("nogreet")
        call.locale = str(msg.get("locale") or "")[:8]
        call.resume = msg.get("resume") or ""
        call.start_muted = bool(msg.get("muted"))     # the page's mute button carries over between calls
        lease = None
        try:
            lease = await asyncio.to_thread(gpu_client.rpc, "/gpu/claim",
                                            {"owner": "tutor", "pid": os.getpid(), "reclaim": True})
            if await call.start():
                call.started = True
                spawn(watchdog(call))
        finally:
            if lease:
                await asyncio.shield(asyncio.to_thread(gpu_client.rpc, "/gpu/ready", lease))
            call.starting = False

    async def control(msg):
        async with call.ctl:              # one settings change at a time
            await call.on_message(msg)

    try:
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                if call.clog and call.started:
                    call.clog.audio(m["bytes"])           # the call's microphone recording (calllog)
                if call.started and call.listener and not call.switching:
                    call.listener.put(m["bytes"])     # ignored by the listener while muted
                    name = call.cfg["avatar"]
                    if name and AVATARS[name]["listen"] and not call.listener.muted:
                        hub.avatars[name].send({"op": "listen"}, m["bytes"])
                continue
            msg = json.loads(m["text"])
            if not call.started:
                if msg.get("type") in ("start", "free_gpu") and not call.starting:
                    call.starting = True
                    spawn(begin(msg))
                continue
            spawn(control(msg))
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        log("call crashed:", repr(e))
    finally:
        for t in list(tasks):
            t.cancel()
        await call.close()
        pump.cancel()
        legend.cancel()
        hub.last_used = time.monotonic()
        if hub.call is call:
            hub.call = None


async def index():
    return FileResponse(os.path.join(STATIC, "index.html"), headers={"Cache-Control": "no-store"})


@app.post("/internal/yield")
async def internal_gpu_yield(request: Request):
    """Private gateway handshake: close any call and release all GPU workers before loading an LLM."""
    global GPU_YIELD_UNTIL
    if not request.client or request.client.host not in ("127.0.0.1", "::1"):
        return JSONResponse({"error": "private endpoint"}, status_code=404)
    GPU_YIELD_UNTIL = time.monotonic() + 60
    call = hub.call
    if call:
        call.js(type="ended", text="A work LLM needs the GPU; this call has ended.")
        await call.ws.close()
        for _ in range(600):
            if hub.call is None:
                break
            await asyncio.sleep(0.1)
        if hub.call is not None:
            return JSONResponse({"released": False, "error": "call is still closing"}, status_code=503)
    async with hub.lock:
        await hub.release()
    return {"released": True, "stopped": call is not None}


VOICES = sorted(d for d in os.listdir(os.path.join(ROOT, "voices")) if os.path.isdir(os.path.join(ROOT, "voices", d)) and not d.startswith("_")) \
    if os.path.isdir(os.path.join(ROOT, "voices")) else []  # until the TTS reports its own


async def info():
    """What the page needs to fill its dropdowns before a call starts."""
    os.makedirs(CHAR_DIR, exist_ok=True)
    voices = (hub.tts.ready or {}).get("voices") or VOICES
    return dict(models=llm_mod.MODELS, voices=voices, fps=FPS,
                avatars=[dict(id=k, label=v["label"], installed=hub.avatars[k].installed, needs=v["needs"], why=v.get("why", ""))
                         for k, v in AVATARS.items()],
                characters=persona_list())


async def calls_list():
    """The call list on the page, newest first."""
    return await asyncio.get_running_loop().run_in_executor(None, calllog.listing)


async def calls_get(cid: str):
    out = await asyncio.get_running_loop().run_in_executor(None, calllog.thread, cid)
    return out if out else JSONResponse({"error": "no such call"}, status_code=404)


async def calls_delete(cid: str):
    if hub.call is not None and hub.call.clog and hub.call.clog.id == cid:
        return JSONResponse({"error": "this call is still running"}, status_code=409)
    return {"deleted": calllog.delete(cid)}


async def face(cid: str):
    """A tutor's picture for the call list."""
    p = next((p for p in personas() if p["id"] == cid and p["image"]), None)
    if p is None:
        return JSONResponse({"error": "no picture"}, status_code=404)
    return FileResponse(os.path.join(CHAR_DIR, p["image"]), headers={"Cache-Control": "max-age=3600"})


async def turns_csv():
    path = os.path.join(LOG_DIR, "turns.csv")
    if not os.path.exists(path):
        return JSONResponse({"error": "no turns logged yet"}, status_code=404)
    return FileResponse(path, media_type="text/csv", filename="turns.csv")


async def upload_character(request: Request, name: str):
    """PUT the raw file body; name = file name (an image, or a short video whose first frame is used)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(name))[:80]
    if not safe.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm")):
        return JSONResponse({"error": "use an image (png/jpg/webp) or a video (mp4/mov/webm)"}, status_code=400)
    body = await request.body()
    if len(body) > 200 << 20:
        return JSONResponse({"error": "file too large"}, status_code=413)
    os.makedirs(CHAR_DIR, exist_ok=True)
    with open(os.path.join(CHAR_DIR, safe), "wb") as f:
        f.write(body)
    return {"name": safe}


# Tailscale Serve publishes the app under /tutor; register every route with and without the prefix.
for prefix in ("", "/tutor"):
    app.add_api_route(prefix + "/", index, methods=["GET"])
    app.add_api_route(prefix + "/api/turns.csv", turns_csv, methods=["GET"])
    app.add_api_route(prefix + "/api/info", info, methods=["GET"])
    app.add_api_route(prefix + "/api/calls", calls_list, methods=["GET"])
    app.add_api_route(prefix + "/api/calls/{cid}", calls_get, methods=["GET"])
    app.add_api_route(prefix + "/api/calls/{cid}", calls_delete, methods=["DELETE"])
    app.add_api_route(prefix + "/api/face/{cid}", face, methods=["GET"])
    app.add_api_route(prefix + "/api/character", upload_character, methods=["PUT"])
    app.add_api_websocket_route(prefix + "/ws", ws_endpoint)
app.add_api_route("/tutor", index, methods=["GET"])
