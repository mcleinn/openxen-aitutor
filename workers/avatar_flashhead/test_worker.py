"""End-to-end test of the FlashHead avatar worker over the real protocol socket.

Start the worker first (cd /opt/tutor/workers/avatar_flashhead && .venv/bin/python worker.py), then:
    .venv/bin/python test_worker.py [speech.wav]

Measures time-to-first-frame for a streamed ~8 s turn (200 ms pieces at ~3x real time), sustained
frames/s, frame count, writes /opt/tutor/logs/flashhead_test.mp4, checks idle rate and flush.
"""
import asyncio
import math
import os
import subprocess
import sys
import tempfile
import time
import wave

sys.path.insert(0, "/opt/tutor/workers")
import protocol  # noqa: E402

FFMPEG = "/opt/tutor/bin/ffmpeg"
LOGS = "/opt/tutor/logs"
UPSTREAM_WAV = "/opt/tutor/third_party/SoulX-FlashHead/examples/podcast_sichuan_16k.wav"
TEST_WAV = os.path.join(LOGS, "flashhead_test_speech_16k.wav")
PIECE_S, SPEEDUP = 0.2, 3.0


def make_wav():
    if not os.path.exists(TEST_WAV):
        os.makedirs(LOGS, exist_ok=True)
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", "1.0", "-t", "8.0", "-i", UPSTREAM_WAV,
                        "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", TEST_WAV], check=True)
    return TEST_WAV


class Rx:
    def __init__(self, client):
        self.c = client
        self.events = []          # (t, header, payload)
        self.ready = asyncio.Event()

    async def run(self):
        try:
            while True:
                h, p = await self.c.recv()
                self.events.append((time.monotonic(), h, p))
                if h.get("ev") == "ready":
                    self.ready.set()
                elif h.get("ev") == "error":
                    print("WORKER ERROR:", h.get("msg"))
        except (asyncio.IncompleteReadError, ConnectionError):
            pass

    def since(self, t0, ev=None, tid=None):
        return [(t, h, p) for t, h, p in self.events if t >= t0 and (ev is None or h.get("ev") == ev)
                and (tid is None or h.get("id") == tid)]


async def stream_turn(client, tid, pcm, stop_after=None):
    piece = int(PIECE_S * 16000) * 2
    t0 = time.monotonic()
    for k, off in enumerate(range(0, len(pcm), piece)):
        if stop_after is not None and stop_after():
            return t0
        last = off + piece >= len(pcm)
        client.send({"op": "audio", "id": tid, "final": last}, pcm[off:off + piece])
        await client.writer.drain()
        await asyncio.sleep(max(0.0, t0 + (k + 1) * PIECE_S / SPEEDUP - time.monotonic()))
    return t0


def idle_rate(rx, t_a, t_b):
    ev = [t for t, h, _ in rx.events if h.get("ev") == "idle" and t_a <= t <= t_b]
    return len(ev) / (t_b - t_a), len(ev)


async def main():
    wav_path = sys.argv[1] if len(sys.argv) > 1 else make_wav()
    with wave.open(wav_path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = w.readframes(w.getnframes())
    dur = len(pcm) / 2 / 16000
    expected = math.ceil(dur * 25)
    client = protocol.Client("avatar_flashhead")
    await client.connect(timeout=600)
    rx = Rx(client)
    task = asyncio.create_task(rx.run())
    print("connected; waiting for ready ...")
    await asyncio.wait_for(rx.ready.wait(), 900)
    ready = [h for _, h, _ in rx.events if h.get("ev") == "ready"][-1]
    print("ready:", ready)
    results = {}

    # ---- idle before speech
    t = time.monotonic()
    await asyncio.sleep(2.0)
    r, n = idle_rate(rx, t + 0.2, time.monotonic())
    print(f"idle before speech: {r:.1f} fps ({n} frames)")
    results["idle_before_fps"] = r

    # ---- turn 1: full streamed turn
    tid = 1
    t0 = await stream_turn(client, tid, pcm)
    t_sent_all = time.monotonic()
    while not rx.since(t0, "done", tid):
        await asyncio.sleep(0.01)
        if time.monotonic() - t0 > 60:
            print("TIMEOUT waiting for done")
            break
    frames = rx.since(t0, "frame", tid)
    t_done = rx.since(t0, "done", tid)[0][0] if rx.since(t0, "done", tid) else None
    first = frames[0][0] - t0 if frames else float("nan")
    fps = (len(frames) - 1) / (frames[-1][0] - frames[0][0]) if len(frames) > 1 else 0
    idxs = [h["idx"] for _, h, _ in frames]
    print(f"turn 1: audio {dur:.2f}s streamed in {t_sent_all - t0:.2f}s")
    print(f"  first frame after first audio piece: {first * 1000:.0f} ms")
    print(f"  frames: {len(frames)} (expected {expected}), idx contiguous: {idxs == list(range(len(idxs)))}")
    print(f"  sustained rate (first->last frame): {fps:.1f} fps; done after last audio piece: "
          f"{(t_done - t_sent_all) * 1000 if t_done else float('nan'):.0f} ms")
    if frames:
        late = max(t - (frames[0][0] + h["idx"] / 25) for t, h, _ in frames)
        print(f"  worst frame lateness vs. real-time playback from the first frame: {late * 1000:.0f} ms "
              f"({'no underrun' if late <= 0 else 'UNDERRUN'})")
        results["underrun_ms"] = max(0.0, late * 1000)
    idle_during = len([1 for t, h, _ in rx.events if h.get("ev") == "idle" and frames and frames[0][0] < t < t_done])
    print(f"  idle frames emitted while speaking: {idle_during}")
    results.update(first_frame_ms=first * 1000, frames=len(frames), expected=expected, fps=fps)

    # mux
    with tempfile.TemporaryDirectory(dir=LOGS) as d:
        for _, h, p in frames:
            with open(os.path.join(d, f"{h['idx']:05d}.jpg"), "wb") as f:
                f.write(p)
        out = os.path.join(LOGS, "flashhead_test.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(d, "%05d.jpg"),
                        "-i", wav_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac",
                        "-shortest", out], check=True)
        print("  wrote", out)

    # ---- idle after the turn (worker resumes once the turn would have finished playing)
    play_end = frames[0][0] + len(frames) / 25 if frames else time.monotonic()
    await asyncio.sleep(max(0, play_end - time.monotonic()) + 3.0)
    first_idle = [t for t, h, _ in rx.events if h.get("ev") == "idle" and t > t_done]
    print(f"  idle resumed {((first_idle[0] - play_end) * 1000) if first_idle else float('nan'):.0f} ms "
          f"after estimated playback end")
    r, n = idle_rate(rx, play_end + 0.5, time.monotonic())
    print(f"idle after speech: {r:.1f} fps ({n} frames)")
    results["idle_after_fps"] = r
    # dump the idle frames around the transition for inspection
    with tempfile.TemporaryDirectory(dir=LOGS) as d:
        seq = [p for _, h, p in frames[-25:]] + [p for t, h, p in rx.events if h.get("ev") == "idle" and t > t_done][:75]
        for k, p in enumerate(seq):
            with open(os.path.join(d, f"{k:05d}.jpg"), "wb") as f:
                f.write(p)
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(d, "%05d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(LOGS, "flashhead_test_to_idle.mp4")], check=True)

    # ---- turn 2: flush mid-turn
    tid = 2
    flushed = {}

    def stop():
        got = len(rx.since(t2, "frame", tid))
        if got >= 30 and "t" not in flushed:
            client.send({"op": "flush"})
            flushed["t"] = time.monotonic()
            flushed["got"] = got
        return "t" in flushed

    t2 = time.monotonic()
    await stream_turn(client, tid, pcm, stop_after=stop)
    while "t" not in flushed:
        await asyncio.sleep(0.005)
        stop()
    await asyncio.sleep(2.0)
    tf = flushed["t"]
    late = [t - tf for t, h, _ in rx.since(tf, "frame", tid)]
    done2 = rx.since(t2, "done", tid)
    print(f"flush: sent after {flushed['got']} frames; speech frames after flush: {len(late)} "
          f"(last {max(late) * 1000 if late else 0:.0f} ms after flush); done after flush: {bool(done2)}")
    idle_after_flush = [t for t, h, _ in rx.events if h.get("ev") == "idle" and t > tf]
    print(f"  first idle frame {((idle_after_flush[0] - tf) * 1000) if idle_after_flush else float('nan'):.0f} ms after flush")
    r, n = idle_rate(rx, tf + 0.5, tf + 2.0)
    print(f"  idle after flush: {r:.1f} fps")
    results.update(flush_late_frames=len(late), flush_last_ms=max(late) * 1000 if late else 0, idle_after_flush_fps=r)

    ok = (results["frames"] == expected and results["fps"] > 25 and 23 <= results["idle_after_fps"] <= 27
          and results["flush_last_ms"] <= 200)
    print("RESULT", "PASS" if ok else "FAIL", results)
    client.close()
    task.cancel()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
