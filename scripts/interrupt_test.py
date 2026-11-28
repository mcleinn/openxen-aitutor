#!/usr/bin/env python
"""Interruption behaviour test against the running orchestrator (takes over any call).

  interrupt_test.py <avatar> <tutor> <wav spoken by the "user" 2.5 s into the reply>

Asks a question with a long answer, then plays the WAV as microphone audio while the tutor talks and
reports what happened: ignored (tutor went on), or interrupted (and what the tutor said next).
"""
import asyncio, json, struct, sys, time, wave
import websockets

avatar, tutor, wav = sys.argv[1], sys.argv[2], sys.argv[3]
with wave.open(wav) as w:
    pcm = w.readframes(w.getnframes())


async def main():
    async with websockets.connect("ws://127.0.0.1:8792/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "nolog": True, "nogreet": True, "cfg": {"avatar": avatar, "character": tutor}}))
        ev, t_first, n_after = [], None, 0
        ready, done2 = asyncio.Event(), asyncio.Event()
        t_mic_end = None
        state = {"turn_ends": 0, "flush": False, "frames_after_flush": 0}

        async def reader():
            nonlocal t_first
            async for m in ws:
                if isinstance(m, bytes):
                    if m[0] in (1, 2):
                        if t_first is None:
                            t_first = time.monotonic()
                    continue
                j = json.loads(m)
                if j["type"] == "status" and j["text"] == "Ready":
                    ready.set()
                if j["type"] in ("user", "tutor", "aside", "flush", "notice"):
                    print(f"  {time.monotonic() - t0:6.1f}s {j['type']}: {j.get('text', '')[:150]}")
                if j["type"] == "flush":
                    state["flush"] = True
                if j["type"] == "turn_end":
                    state["turn_ends"] += 1
                    if state["turn_ends"] >= (2 if state["flush"] else 1):
                        done2.set()

        t0 = time.monotonic()
        rd = asyncio.create_task(reader())
        await asyncio.wait_for(ready.wait(), 600)
        t0 = time.monotonic()
        await ws.send(json.dumps({"type": "text", "text": "Explain in five or six sentences how a piano produces its sound."}))
        while t_first is None:
            await asyncio.sleep(0.05)
        await asyncio.sleep(2.5)
        print(f"  {time.monotonic() - t0:6.1f}s -- user starts speaking ({len(pcm) / 32000:.1f} s)")
        data = pcm + b"\0" * 32000
        for i in range(0, len(data), 3200):
            await ws.send(data[i:i + 3200])
            await asyncio.sleep(0.1)
        try:
            await asyncio.wait_for(done2.wait(), 60)
        except asyncio.TimeoutError:
            print("  (timed out waiting for the end of the turn)")
        await asyncio.sleep(0.5)
        rd.cancel()
        print("RESULT:", "tutor was interrupted" if state["flush"] else "tutor kept talking")

asyncio.run(main())
