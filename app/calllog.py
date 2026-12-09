"""Call records: one JSON-lines file per call in logs/calls/, for the call list on the page, for
continuing an earlier conversation, and for later analysis.

Nothing here runs on the call's hot path: Log.add() only puts a dict on a queue; one background thread
serialises and writes. Reading (list/thread/history) happens on HTTP requests and at call start.

Line types (every line has "t" = seconds since the call started, and "type"):
  start        ts (epoch), tutor, character, avatar, model, lang, voice, continues (id of the call it continues)
  user         text; note = what Claude was told in addition (interruption context), typed = True if typed
  tutor        text, lang, mood, seg (id of the spoken piece), filler = True for a server-made bridging phrase
  aside        text the user said that did not interrupt ("mhm")
  interrupt    heard = how much of the reply the user had heard
  tool_call    id, name, input
  tool_result  id, content, error
  timing       marks (seconds after the end of the user's speech), fps
  config       cfg (settings changed during the call)
  instrument   sounding, strings: something was already sounding on the instrument when the call started
  mic          the microphone recording (<id>.mic.wav) starts here
  mute         on = True when the user muted the microphone, False when they unmuted it
  error        text
  end          dur (seconds)

Next to each record, <id>.mic.wav holds everything the microphone sent during the call (16 kHz mono,
including while muted), so speech and instrument can be studied on real recordings; second 0 of the
file is at the record's "mic" line (the call is set up before the microphone starts). user/aside lines may carry conf (recogniser word confidence),
music (the instrument was sounding), ignored ("echo": the tutor's own voice; "unsure": low
confidence while the tutor talked) and audio (that utterance in logs/heard/).
"""
import json
import os
import queue
import re
import secrets
import threading
import time
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "logs", "calls")
ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")

MIC_KEEP_BYTES = int(float(os.environ.get("TUTOR_MIC_KEEP_GB", "5")) * 1e9)   # all .mic.wav together
MIC_MIN_FREE = 20e9          # no recording while the disk has less free space than this

_q = queue.SimpleQueue()


def _mic_room():
    """Delete the oldest recordings beyond MIC_KEEP_BYTES; False if the disk is too full to record."""
    try:
        wavs = sorted((f for f in os.listdir(DIR) if f.endswith(".mic.wav")), reverse=True)
        total = 0
        for f in wavs:
            p = os.path.join(DIR, f)
            total += os.path.getsize(p)
            if total > MIC_KEEP_BYTES:
                os.unlink(p)
        st = os.statvfs(DIR)
        return st.f_bavail * st.f_frsize > MIC_MIN_FREE
    except Exception as e:
        print("calllog mic:", repr(e), flush=True)
        return False
_summaries = {}          # id -> (mtime, size, summary)


def _writer():
    files, written, no_room = {}, {}, set()
    while True:
        path, obj = _q.get()
        try:
            if obj is None:
                no_room.discard(path)
                written.pop(path, None)
                f = files.pop(path, None)
                if f:
                    f.close()
                continue
            f = files.get(path)
            if isinstance(obj, bytes):              # microphone audio
                if f is None:
                    if path in no_room:
                        continue
                    os.makedirs(DIR, exist_ok=True)
                    if not _mic_room():
                        no_room.add(path)
                        print("calllog: not recording the microphone, disk nearly full", flush=True)
                        continue
                    f = files[path] = wave.open(path, "wb")
                    f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
                    written[path] = 0
                f.writeframes(obj)                   # also keeps the header valid
                written[path] += len(obj)
                if written[path] % (32000 * 600) < len(obj) and not _mic_room():   # every ~10 min
                    files.pop(path).close()
                    no_room.add(path)
                continue
            if f is None:
                os.makedirs(DIR, exist_ok=True)
                f = files[path] = open(path, "a", encoding="utf-8")
            f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
            f.flush()
        except Exception as e:          # a full disk must not take the call down
            print("calllog:", repr(e), flush=True)


threading.Thread(target=_writer, name="calllog", daemon=True).start()


def path_of(cid):
    return os.path.join(DIR, cid + ".jsonl") if ID.match(cid or "") else None


class Log:
    def __init__(self, **meta):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        self.path = path_of(self.id)
        self.mic = self.path[:-6] + ".mic.wav"
        self.mic_started = False
        self.t0 = time.monotonic()
        self.add("start", ts=round(time.time(), 1), **meta)

    def add(self, kind, **kw):
        _q.put((self.path, dict(t=round(time.monotonic() - self.t0, 2), type=kind, **kw)))

    def audio(self, pcm16: bytes):
        """Microphone audio as it arrives (written by the background thread)."""
        if not self.mic_started:            # where second 0 of <id>.mic.wav lies in the record
            self.mic_started = True
            self.add("mic", note="the microphone recording starts here")
        _q.put((self.mic, bytes(pcm16)))

    def close(self):
        self.add("end", dur=round(time.monotonic() - self.t0, 1))
        _q.put((self.path, None))
        _q.put((self.mic, None))


def read(cid):
    p = path_of(cid)
    out = []
    if p and os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def summary(cid):
    p = path_of(cid)
    try:
        st = os.stat(p)
    except (OSError, TypeError):
        return None
    hit = _summaries.get(cid)
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    ev = read(cid)
    if not ev or ev[0].get("type") != "start":
        return None
    s = ev[0]
    end = next((e for e in reversed(ev) if e["type"] == "end"), None)
    said = [e for e in ev if e["type"] in ("user", "tutor")]
    out = dict(id=cid, ts=s.get("ts"), tutor=s.get("tutor", ""), character=s.get("character", ""),
               avatar=s.get("avatar", ""), model=s.get("model", ""), lang=s.get("lang", ""),
               continues=s.get("continues") or "", dur=end["dur"] if end else ev[-1]["t"], open=end is None,
               turns=sum(e["type"] == "user" for e in ev), tools=sum(e["type"] == "tool_call" for e in ev),
               preview=(said[-1]["text"] if said else "")[:140])
    _summaries[cid] = (st.st_mtime, st.st_size, out)
    return out


def listing(limit=300):
    try:
        ids = sorted((f[:-6] for f in os.listdir(DIR) if f.endswith(".jsonl")), reverse=True)
    except OSError:
        return []
    out = [s for s in (summary(i) for i in ids[:limit]) if s]
    return out


def last_with(character):
    """Id of the most recent call with this tutor in which the user said something ("" if none)."""
    for c in listing():
        if c["character"] == character and c["turns"]:
            return c["id"]
    return ""


def chain(cid, depth=30):
    """The call and the calls it continues, oldest first."""
    ids = []
    while cid and ID.match(cid) and cid not in ids and len(ids) < depth:
        s = summary(cid)
        if not s:
            break
        ids.append(cid)
        cid = s["continues"]
    return ids[::-1]


def _text(content, limit):
    if isinstance(content, list):
        content = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    content = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return content if len(content) <= limit else content[:limit] + " …"


def thread(cid):
    """What the page shows for a call: every call of the conversation with its spoken lines and tool use."""
    out = []
    for i in chain(cid):
        items = []
        for e in read(i):
            k = e["type"]
            if k in ("user", "tutor", "aside"):
                items.append(dict(type=k, t=e["t"], text=e.get("text", "")))
            elif k == "tool_call":
                items.append(dict(type="tool", t=e["t"], id=e.get("id"), name=e.get("name", ""),
                                  input=_text(e.get("input"), 400)))
            elif k == "tool_result":
                for it in reversed(items):
                    if it["type"] == "tool" and it.get("id") == e.get("id"):
                        it["result"], it["error"] = _text(e.get("content"), 600), bool(e.get("error"))
                        break
        out.append(dict(summary(i), items=items))
    return out


def history(cid, limit=60):
    """[("u"|"a", text)] of the conversation, for the tutor's prompt when a call is continued."""
    out = []
    for i in chain(cid):
        for e in read(i):
            if e["type"] == "user":
                out.append(("u", e.get("text", "")))
            elif e["type"] == "tutor" and not e.get("filler"):
                if out and out[-1][0] == "a":
                    out[-1] = ("a", out[-1][1] + " " + e.get("text", ""))
                else:
                    out.append(("a", e.get("text", "")))
    return out[-limit:]


# Tools whose input sets up something on the instrument (a drone, a click, lit keys, an exercise). Their exact
# input from earlier calls goes into the tutor's prompt, so a repeated exercise can be set up exactly as before.
SETTING_TOOLS = {"drone", "rhythm", "play_along", "improvise", "run_exercise", "demo", "set_lights", "play_piece"}
NOT_SETTINGS = {"stop", "status", "patterns", "calibrate", "list"}


def settings(cid, calls=4):
    """[(when, tool, input)]: per call, the last input of each tool (and action), for the last `calls` calls of the
    conversation that set anything up; oldest first. Per call, so a later experiment does not hide what an earlier
    exercise used."""
    out = []
    for i in chain(cid):
        ev = read(i)
        t0 = ev[0].get("ts", 0) if ev else 0
        last = {}
        for e in ev:
            if e["type"] != "tool_call":
                continue
            name = (e.get("name") or "").split("__")[-1]
            inp = e.get("input") if isinstance(e.get("input"), dict) else {}
            act = str(inp.get("action", ""))
            if name not in SETTING_TOOLS or act in NOT_SETTINGS:
                continue
            last.pop((name, act), None)              # re-insert: keeps the order of last use
            last[(name, act)] = (time.strftime("%d %b %H:%M", time.localtime(t0 + e["t"])), name, inp)
        if last:
            out.append(list(last.values()))
    return [r for call in out[-calls:] for r in call]


def delete(cid):
    p = path_of(cid)
    if p and os.path.exists(p):
        os.unlink(p)
        heard = os.path.join(ROOT, "logs", "heard")
        for f in [p[:-6] + ".mic.wav"] + [os.path.join(heard, f) for f in
                                         (os.listdir(heard) if os.path.isdir(heard) else []) if f.startswith(cid + "-")]:
            if os.path.exists(f):
                os.unlink(f)
        _summaries.pop(cid, None)
        return True
    return False
