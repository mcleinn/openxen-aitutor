"""End-to-end test for the avatar_avtr1 worker (start worker.py first).

  /opt/tutor/workers/avatar_avtr1/.venv/bin/python test_worker.py

1. listen phase: streams /opt/tutor/logs/q_de.wav as `listen` (100 ms pieces, real time), records idle frames
2. speech phase: feeds /opt/tutor/logs/q_en.wav as tutor `audio` (200 ms pieces at 1.5x real time),
   measures first-frame latency, speech-frame rate, frame count vs ceil(dur*25), then idle resumption
3. flush phase: second turn, flush after 15 speech frames, checks no speech frames > 200 ms after flush
Writes /opt/tutor/logs/avtr1_test.mp4 and sample frames to /opt/tutor/logs/avtr1_frames/.
"""
import asyncio
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

sys.path.insert(0, "/opt/tutor/workers")
import protocol  # noqa: E402

LOGS = "/opt/tutor/logs"
FFMPEG = "/opt/tutor/bin/ffmpeg"
FRAMES_DIR = os.path.join(LOGS, "avtr1_frames")


def read_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def write_wav(path, pcm):
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(pcm.astype(np.int16).tobytes())


class Recorder:
    def __init__(self, cli):
        self.cli, self.events = cli, []   # (t, header, payload)
        self.task = asyncio.create_task(self._run())

    async def _run(self):
        while True:
            h, p = await self.cli.recv()
            self.events.append((time.monotonic(), h, p))
            if h.get("ev") == "error":
                print("WORKER ERROR:", h.get("msg"))

    def since(self, t0, ev=None):
        return [e for e in self.events if e[0] >= t0 and (ev is None or e[1].get("ev") == ev)]


async def mic(cli, pcm, stop):
    """Continuous user-mic stream: pcm first, then silence, 100 ms pieces in real time."""
    piece, t0, i = 1600, time.monotonic(), 0
    while not stop.is_set():
        seg = pcm[i * piece:(i + 1) * piece]
        if len(seg) < piece:
            seg = np.concatenate([seg, np.zeros(piece - len(seg), np.int16)])
        cli.send({"op": "listen"}, seg.tobytes())
        i += 1
        await asyncio.sleep(max(0.0, t0 + i * 0.1 - time.monotonic()))


async def feed_turn(cli, tid, pcm, speed=1.5, piece=3200, stop_after=None):
    n = math.ceil(len(pcm) / piece)
    t0 = time.monotonic()
    for i in range(n):
        if stop_after is not None and stop_after.is_set():
            return t0
        seg = pcm[i * piece:(i + 1) * piece]
        cli.send({"op": "audio", "id": tid, "final": i == n - 1}, seg.tobytes())
        await asyncio.sleep(max(0.0, t0 + (i + 1) * piece / 16000 / speed - time.monotonic()))
    return t0


def fps_of(evts):
    if len(evts) < 2:
        return 0.0
    return (len(evts) - 1) / (evts[-1][0] - evts[0][0])


async def main():
    q_de, q_en = read_wav(f"{LOGS}/q_de.wav"), read_wav(f"{LOGS}/q_en.wav")
    cli = protocol.Client("avatar_avtr1")
    await cli.connect(timeout=600)
    h, _ = await cli.recv()
    assert h.get("ev") == "ready", h
    print("ready:", h)
    rec = Recorder(cli)
    ok = True

    # ---------------------------------------------------------------- 1. listen
    await asyncio.sleep(1.0)
    t_listen = time.monotonic()
    stop = asyncio.Event()
    mic_task = asyncio.create_task(mic(cli, q_de, stop))
    await asyncio.sleep(len(q_de) / 16000 + 0.6)
    idle = rec.since(t_listen, "idle")
    ifps = fps_of(idle)
    gaps = np.diff([e[0] for e in idle]) if len(idle) > 2 else np.array([0])
    print(f"[listen] {len(idle)} idle frames in {time.monotonic() - t_listen:.2f}s, fps={ifps:.2f}, "
          f"max gap {gaps.max() * 1000:.0f}ms")
    ok &= abs(ifps - 25) < 2.0
    listen_frames = [e[2] for e in idle]
    # mic continues with silence from here on (q_de is exhausted)

    # ---------------------------------------------------------------- 2. speech
    t_sp = time.monotonic()
    await feed_turn(cli, 1, q_en)
    while not any(e[1].get("ev") == "done" and e[1].get("id") == 1 for e in rec.events):
        if time.monotonic() - t_sp > 30:
            print("!! no done for turn 1")
            ok = False
            break
        await asyncio.sleep(0.02)
    t_done = time.monotonic()
    frames = [e for e in rec.since(t_sp, "frame") if e[1].get("id") == 1]
    idx = [e[1]["idx"] for e in frames]
    expected = math.ceil(len(q_en) / 16000 * 25)
    lat = frames[0][0] - t_sp if frames else float("nan")
    gen_fps = fps_of(frames)
    idle_during = len([e for e in rec.since(frames[0][0] if frames else t_sp, "idle") if e[0] <= t_done])
    print(f"[speech] audio {len(q_en) / 16000:.2f}s fed at 1.5x; first frame {lat * 1000:.0f}ms after first audio; "
          f"{len(frames)} frames (expected {expected}), idx in order: {idx == list(range(len(idx)))}; "
          f"frame rate {gen_fps:.1f} fps; done {(t_done - t_sp):.2f}s after first audio; "
          f"idle frames interleaved during turn: {idle_during}")
    ok &= len(frames) == expected and idx == list(range(expected))
    # idle resumption after the turn's playback
    await asyncio.sleep(max(0.5, len(q_en) / 16000 + 1.5 - (time.monotonic() - t_sp)) + 2.0)
    post = rec.since(t_done, "idle")
    post_fps = fps_of(post[5:]) if len(post) > 6 else 0
    print(f"[post] first idle frame {(post[0][0] - frames[0][0]) if post and frames else float('nan'):.2f}s after "
          f"first speech frame (turn is {len(q_en) / 16000:.2f}s); idle fps afterwards {post_fps:.2f}")
    ok &= abs(post_fps - 25) < 2.0
    post_frames = [e[2] for e in post]

    # ---------------------------------------------------------------- 3. flush
    stop_feed = asyncio.Event()
    t_f0 = time.monotonic()
    feed = asyncio.create_task(feed_turn(cli, 2, q_en, stop_after=stop_feed))
    while len([e for e in rec.since(t_f0, "frame") if e[1].get("id") == 2]) < 15:
        await asyncio.sleep(0.005)
        if time.monotonic() - t_f0 > 10:
            break
    t_flush = time.monotonic()
    cli.send({"op": "flush"})
    stop_feed.set()
    await feed
    await asyncio.sleep(1.5)
    late = [e for e in rec.since(t_flush, "frame") if e[1].get("id") == 2]
    late200 = [e for e in late if e[0] > t_flush + 0.2]
    after = rec.since(t_flush, "idle")
    print(f"[flush] speech frames after flush: {len(late)} (>{200}ms: {len(late200)}); "
          f"first idle {((after[0][0] - t_flush) * 1000) if after else float('nan'):.0f}ms after flush; "
          f"idle fps after flush {fps_of(after[3:]):.2f}; done for flushed turn: "
          f"{any(e[1].get('ev') == 'done' and e[1].get('id') == 2 for e in rec.events)}")
    ok &= not late200 and bool(after)

    stop.set()
    await mic_task
    rec.task.cancel()
    cli.close()

    # ---------------------------------------------------------------- mux
    tmp = tempfile.mkdtemp(prefix="avtr1_test_")
    seq = listen_frames + [e[2] for e in frames] + post_frames[:50]
    for i, jpg in enumerate(seq):
        with open(os.path.join(tmp, f"{i:06d}.jpg"), "wb") as f:
            f.write(jpg)
    nl, ns = len(listen_frames), len(frames)
    audio = np.concatenate([
        np.pad(q_de, (0, max(0, nl * 640 - len(q_de))))[:nl * 640],
        np.pad(q_en, (0, max(0, ns * 640 - len(q_en))))[:ns * 640],
        np.zeros(min(50, len(post_frames)) * 640, np.int16)])
    write_wav(os.path.join(tmp, "a.wav"), audio)
    out = os.path.join(LOGS, "avtr1_test.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(tmp, "%06d.jpg"),
                    "-i", os.path.join(tmp, "a.wav"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", "-shortest", out], check=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)
    picks = {"listen_000": 0, "listen_mid": nl // 2, "speech_a": nl + ns // 4, "speech_b": nl + ns // 2,
             "speech_c": nl + 3 * ns // 4}
    for name, i in picks.items():
        if i < len(seq):
            shutil.copy(os.path.join(tmp, f"{i:06d}.jpg"), os.path.join(FRAMES_DIR, f"{name}.jpg"))
    shutil.rmtree(tmp)
    print(f"wrote {out} ({len(seq)} frames: {nl} listen-idle, {ns} speech, {min(50, len(post_frames))} post-idle); "
          f"sample frames in {FRAMES_DIR}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
