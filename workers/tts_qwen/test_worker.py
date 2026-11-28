"""Client-side test for the tts_qwen worker. Does not start the worker.

Run (worker already running):  cd /opt/tutor/workers/tts_qwen && .venv/bin/python test_worker.py
"""
import asyncio
import sys
import time
import wave

sys.path.insert(0, "/opt/tutor/workers")
import protocol  # noqa: E402

CASES = [
    ("en", "Great job! Now let's look at how fractions work when you add them together.", ""),
    ("de", "Sehr gut! Jetzt schauen wir uns an, wie man Brüche zusammenzählt.", ""),
    ("en", "Don't worry, mistakes are part of learning. Let's try that one again together.",
     "Warm and encouraging, speaking gently and kindly."),
    ("de", "Keine Sorge, Fehler gehören zum Lernen dazu. Versuchen wir es noch einmal.",
     "Warm and encouraging, speaking gently and kindly."),
]
CANCEL_TEXT = ("This is a deliberately long sentence that keeps going and going so that we can "
               "interrupt it in the middle and check that the audio stops promptly, and also that "
               "the next queued sentence is discarded instead of being spoken afterwards.")


def write_wav(path, pcm, sr):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


async def main():
    c = protocol.Client("tts_qwen")
    await c.connect()
    t_conn = time.time()
    h, _ = await asyncio.wait_for(c.recv(), 300)
    assert h["ev"] == "ready", h
    sr = h["sr"]
    print(f"ready after {time.time() - t_conn:.1f}s: sr={sr} voices={h['voices']}")
    results = []
    ok = True
    for i, (lang, text, instruct) in enumerate(CASES):
        t0 = time.time()
        c.send({"op": "synth", "id": 1, "seq": i, "text": text, "lang": lang, "instruct": instruct, "voice": ""})
        pcm, ttfa, chunks = bytearray(), None, []
        while True:
            h, p = await asyncio.wait_for(c.recv(), 60)
            if h["ev"] == "audio":
                assert h["id"] == 1 and h["seq"] == i, h
                if ttfa is None:
                    ttfa = time.time() - t0
                chunks.append(len(p) / 2 / sr)
                pcm += p
            elif h["ev"] == "done":
                break
            elif h["ev"] == "error":
                print("ERROR", h)
                ok = False
        total = time.time() - t0
        dur = len(pcm) / 2 / sr
        path = f"/opt/tutor/logs/tts_test_{i}_{lang}{'_instruct' if instruct else ''}.wav"
        write_wav(path, bytes(pcm), sr)
        rtf = total / dur if dur else float("inf")
        results.append((lang, bool(instruct), ttfa, total, dur, rtf, len(chunks)))
        print(f"[{i}] {lang}{' +instruct' if instruct else ''}: ttfa={ttfa * 1000:.0f}ms total={total:.2f}s "
              f"audio={dur:.2f}s rtf={rtf:.2f} chunks={len(chunks)} "
              f"(first {chunks[0] * 1000:.0f}ms, median {sorted(chunks)[len(chunks) // 2] * 1000:.0f}ms) -> {path}")
        if dur < 1.0:
            ok = False

    # --- cancel test: long sentence + a queued one; cancel ~0.8 s after first audio
    t0 = time.time()
    c.send({"op": "synth", "id": 2, "seq": 0, "text": CANCEL_TEXT, "lang": "en", "instruct": "", "voice": ""})
    c.send({"op": "synth", "id": 2, "seq": 1, "text": "You should never hear this sentence.", "lang": "en",
            "instruct": "", "voice": ""})
    pcm, first = bytearray(), None
    while True:
        h, p = await asyncio.wait_for(c.recv(), 30)
        if h["ev"] == "audio":
            pcm += p
            first = first or time.time()
            if time.time() - first > 0.8:
                break
        elif h["ev"] == "done":
            print("cancel test: sentence finished before cancel could be sent (unexpected)")
            ok = False
            break
    t_cancel = time.time()
    c.send({"op": "cancel"})
    last_audio, after, events = None, 0, []
    try:
        while True:
            h, p = await asyncio.wait_for(c.recv(), 2.0)
            events.append(h)
            if h["ev"] == "audio":
                last_audio = time.time() - t_cancel
                after += len(p)
    except asyncio.TimeoutError:
        pass
    write_wav("/opt/tutor/logs/tts_test_cancel.wav", bytes(pcm), sr)
    stop_ms = (last_audio or 0) * 1000
    seen_seq1 = any(e.get("seq") == 1 for e in events)
    print(f"cancel: audio before cancel={len(pcm) / 2 / sr:.2f}s; after cancel {after / 2 / sr * 1000:.0f}ms of "
          f"audio, last chunk {stop_ms:.0f}ms after cancel; events after cancel={[e['ev'] for e in events]}; "
          f"queued seq1 spoken={seen_seq1}")
    if stop_ms > 150 or seen_seq1 or any(e["ev"] == "done" for e in events):
        ok = False

    # --- worker still usable after cancel
    t0 = time.time()
    c.send({"op": "synth", "id": 3, "seq": 0, "text": "Ready for the next question?", "lang": "en",
            "instruct": "", "voice": ""})
    got, ttfa = 0, None
    while True:
        h, p = await asyncio.wait_for(c.recv(), 30)
        if h["ev"] == "audio":
            assert h["id"] == 3, h
            ttfa = ttfa or time.time() - t0
            got += len(p)
        elif h["ev"] == "done":
            break
    print(f"after-cancel request: ttfa={ttfa * 1000:.0f}ms audio={got / 2 / sr:.2f}s")
    c.close()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
