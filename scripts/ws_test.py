#!/usr/bin/env python
"""End-to-end test client: plays the browser's role against the running orchestrator.

  ws_test.py [--avatar flashhead|avtr1|""] [--model fable] [--lang auto]
             [--wav file16k.wav | --text "Hello"] [--interrupt] [--url ws://127.0.0.1:8792/ws]

With --wav the file is streamed as microphone audio in real time (so VAD and speech recognition are
tested); with --text the message is sent as typed text. Writes the reply to logs/ws_test.wav and,
if frames arrive, logs/ws_test.mp4. Run with app/.venv/bin/python.
"""
import argparse
import asyncio
import json
import os
import struct
import subprocess
import sys
import time
import wave

import numpy as np
import websockets

p = argparse.ArgumentParser()
p.add_argument("--url", default="ws://127.0.0.1:8792/ws")
p.add_argument("--avatar", default="")
p.add_argument("--model", default="fable")
p.add_argument("--lang", default="auto")
p.add_argument("--character", default="")
p.add_argument("--wav")
p.add_argument("--text", default="Hello! Can you explain in two sentences what a major scale is?")
p.add_argument("--interrupt", action="store_true", help="send a stop 1.5 s after the reply starts")
p.add_argument("--log", action="store_true", help="keep a call record (logs/calls), as a real call does")
p.add_argument("--greet", action="store_true", help="let the tutor speak first, as in a real call; then only that greeting is recorded")
p.add_argument("--locale", default="en")
p.add_argument("--resume", default="", help="id of an earlier call to continue, or: last")
p.add_argument("--timeout", type=float, default=90)
args = p.parse_args()
LOGS = "/opt/tutor/logs"


async def main():
    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "cfg": dict(avatar=args.avatar, model=args.model, lang=args.lang, character=args.character),
                                  "nolog": not args.log, "nogreet": not args.greet, "locale": args.locale, "resume": args.resume}))
        sr, audio, frames, idle, t_first, t_sent, t_last = 24000, bytearray(), [], 0, None, None, None
        arrivals = []
        ready = asyncio.Event()
        done = asyncio.Event()
        result = {}

        async def reader():
            nonlocal sr, idle, t_first, t_last
            async for m in ws:
                if isinstance(m, bytes):
                    kind, (tid, idx, alen) = m[0], struct.unpack("<III", m[1:13])
                    if kind == 3:
                        idle += 1
                        continue
                    if t_first is None:
                        t_first = time.monotonic()
                    t_last = time.monotonic()
                    audio.extend(m[13:13 + alen])
                    if kind == 1:
                        frames.append(m[13 + alen:])
                    arrivals.append((time.monotonic(), len(audio) / 2 / sr))
                    continue
                j = json.loads(m)
                if j["type"] == "hello":
                    sr = j["sr"]
                    print("hello: sr", sr, "voices", j["voices"][:6], "avatars",
                          [(a["id"], a["installed"]) for a in j["avatars"]])
                elif j["type"] == "status":
                    print("status:", j["text"])
                    if j["text"] in ("Ready", "Voice only") and "hello" in result:
                        ready.set()
                    result["hello"] = True
                elif j["type"] in ("user", "tutor", "notice", "ended", "gpu_busy", "flush", "avatar"):
                    print(f"{j['type']}:", j.get("text", j))
                elif j["type"] == "turn_end":
                    result.setdefault("marks", j["marks"])
                    if not j.get("more"):
                        done.set()

        rd = asyncio.create_task(reader())
        await asyncio.wait_for(ready.wait(), 900)
        await asyncio.sleep(0.5)
        if args.greet:
            pass                                     # the tutor opens; just wait for that turn to end
        elif args.wav:
            with wave.open(args.wav) as w:
                assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono PCM16"
                pcm = w.readframes(w.getnframes())
            pcm += b"\0" * 32000
            for i in range(0, len(pcm), 3200):
                await ws.send(pcm[i:i + 3200])
                await asyncio.sleep(0.1)
            t_sent = time.monotonic() - 1.0          # speech ended one second before the padding ran out
        else:
            await ws.send(json.dumps({"type": "text", "text": args.text}))
            t_sent = time.monotonic()
        if args.greet:
            t_sent = time.monotonic()
        if args.interrupt:
            while t_first is None:
                await asyncio.sleep(0.05)
            await asyncio.sleep(1.5)
            n = len(frames)
            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.sleep(1.5)
            print(f"interrupt: {len(frames) - n} speech frames arrived after stop (should be near 0)")
        else:
            await asyncio.wait_for(done.wait(), args.timeout)
        await asyncio.sleep(1.2)
        rd.cancel()

    dur = len(audio) / 2 / sr
    print(f"\nreply audio {dur:.2f} s, speech frames {len(frames)} (expected ~{dur * 25:.0f}), idle frames {idle}")
    if t_first:
        print(f"first audio/frame arrived {t_first - t_sent:.2f} s after the user finished")
        if len(frames) > 25:
            print(f"avatar generation speed {len(frames) / max(t_last - t_first, 1e-3):.1f} frames/s (needs > 25)")
    # Would the browser run dry? It starts playing 0.12 s after the first packet; every packet must be
    # there before the audio position it ends at is reached.
    if arrivals:
        t0, played_to, stall, stalls = arrivals[0][0] + 0.12, 0.0, 0.0, 0
        prev_end = 0.0
        for t, end in arrivals:
            late = t - (t0 + stall + prev_end)       # packet arrived after playback reached its start
            if late > 0.005:
                stall += late
                stalls += 1
            prev_end = end
        print(f"playback: {stalls} stalls, {stall:.2f} s of silence gaps in total")
    print("server marks (s after end of speech):", result.get("marks"))
    with wave.open(f"{LOGS}/ws_test.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(audio))
    if frames:
        ff = subprocess.Popen(["/opt/tutor/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "25",
                               "-i", "-", "-i", f"{LOGS}/ws_test.wav", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-shortest", f"{LOGS}/ws_test.mp4"], stdin=subprocess.PIPE)
        ff.communicate(b"".join(frames))
        print("wrote", f"{LOGS}/ws_test.mp4")
    ok = bool(audio) and (not args.avatar or frames)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


asyncio.run(main())
