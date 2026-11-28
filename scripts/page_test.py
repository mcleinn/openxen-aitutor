#!/usr/bin/env python
"""Run the real test page in headless Chrome (fake microphone) and watch what the canvas does.

  page_test.py [avatar] [tutor]      e.g. page_test.py flashhead clara

Starts a call, types a question, then samples the canvas every 200 ms and reports, per phase (before /
during / after the reply), how many samples showed a new picture. Takes over any call in progress.
Run with app/.venv/bin/python.
"""
import asyncio, json, subprocess, sys, tempfile, time, urllib.request
import websockets

avatar = sys.argv[1] if len(sys.argv) > 1 else "flashhead"
tutor = sys.argv[2] if len(sys.argv) > 2 else "clara"
PORT = 9333
SAMPLE = """(() => { const c = document.getElementById('cv'); const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
  let h = 0; for (let i = 0; i < d.length; i += 97) h = (h * 31 + d[i]) >>> 0;
  return JSON.stringify({h, speaking, frames: frames.length, played, pushed, status: document.getElementById('status').textContent,
    notice: document.getElementById('notice').textContent, cap: document.getElementById('capTutor').textContent.length}); })()"""


async def main():
    prof = tempfile.mkdtemp(prefix="tutorchrome")
    chrome = subprocess.Popen(["/opt/google/chrome/chrome", "--headless=new", f"--remote-debugging-port={PORT}",
                               f"--user-data-dir={prof}", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                               "--autoplay-policy=no-user-gesture-required", "--no-first-run", "--mute-audio",
                               "--window-size=1200,900", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                break
            except Exception:
                await asyncio.sleep(0.2)
        page = next(t for t in tabs if t["type"] == "page")
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as cdp:
            n = 0
            errors = []

            async def call(method, **params):
                nonlocal n
                n += 1
                await cdp.send(json.dumps({"id": n, "method": method, "params": params}))
                while True:
                    m = json.loads(await cdp.recv())
                    if m.get("method") == "Runtime.exceptionThrown":
                        errors.append(m["params"]["exceptionDetails"].get("exception", {}).get("description", "?")[:300])
                    if m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] == "error":
                        errors.append("console: " + str(m["params"]["args"][0].get("value"))[:300])
                    if m.get("id") == n:
                        return m.get("result", {})

            async def ev(expr):
                r = await call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
                return r.get("result", {}).get("value")

            await call("Runtime.enable")
            await call("Page.enable")
            await call("Page.navigate", url="http://127.0.0.1:8792/tutor/?nolog=1")
            await asyncio.sleep(2)
            await ev(f"document.getElementById('avatar').value='{avatar}'; document.getElementById('character').value='{tutor}'; showCharacters(); 1")
            print("dropdowns:", await ev("JSON.stringify(['avatar','character','model','voice'].map(i => document.getElementById(i).value + ' / ' + document.getElementById(i).options.length + ' options'))"))
            await ev("document.getElementById('call').click(); 1")
            await ev("window.__log = []; const _oj = onJson; onJson = m => { __log.push(m.type + ':' + (m.text || m.name || '')); _oj(m); }; 1")
            last, t0, shot_done = None, time.monotonic(), False
            for _ in range(600):
                s = json.loads(await ev(SAMPLE))
                if s["status"] != last:
                    last = s["status"]
                    print(f"  {time.monotonic() - t0:5.1f}s status: {last}")
                if s["status"] in ("Ready", "Not connected"):
                    break
                if time.monotonic() - t0 > 4 and not shot_done:
                    shot_done = True
                    import base64
                    sh = await call("Page.captureScreenshot", format="jpeg", quality=70)
                    open("/opt/tutor/logs/page_loading.jpg", "wb").write(base64.b64decode(sh["data"]))
                    print("  overlay while loading:", await ev("document.getElementById('ovText').textContent + ' | ' + document.getElementById('ovSub').textContent"))
                await asyncio.sleep(0.5)
            print("  messages:", await ev("JSON.stringify(__log.slice(-12))"), "| ws state", await ev("ws ? ws.readyState : -1"))
            print("status:", s["status"], "| notice:", s["notice"])
            phases = {"before": [], "during": [], "after": []}
            phase, t_after = "before", None
            t0 = time.monotonic()
            asked = False
            while True:
                s = json.loads(await ev(SAMPLE))
                now = time.monotonic() - t0
                if phase == "before" and now > 3 and not asked:
                    asked = True
                    await ev("ws.send(JSON.stringify({type:'text', text:'Say two short sentences about pianos.'})); 1")
                if phase == "before" and s["speaking"]:
                    phase = "during"
                elif phase == "during" and not s["speaking"] and s["frames"] == 0:
                    phase, t_after = "after", now
                phases[phase].append(s["h"])
                if (phase == "after" and now - t_after > 8) or now > 90:
                    break
                await asyncio.sleep(0.2)
            for k, v in phases.items():
                changes = sum(1 for a, b in zip(v, v[1:]) if a != b)
                print(f"{k:7s}: {len(v)} samples, picture changed in {changes} of {max(len(v) - 1, 0)}")
            print("final state:", s)
            # switch tutor mid-call: the canvas must go black at once and stay black until the new face is ready
            other = "david" if tutor == "clara" else "clara"
            OV = "JSON.stringify({ov: document.getElementById('voiceonly').style.display !== 'none', text: document.getElementById('voiceonly').textContent, h: JSON.parse(" + SAMPLE + ").h, gate})"
            await ev(f"document.getElementById('character').value='{other}'; document.getElementById('character').onchange(); 1")
            seen, t0 = [], time.monotonic()
            while time.monotonic() - t0 < 60:
                o = json.loads(await ev(OV))
                seen.append(o)
                if not o["ov"] and len(seen) > 3:
                    break
                await asyncio.sleep(0.1)
            black = {o["h"] for o in seen if o["ov"]}
            print(f"switch to {other}: overlay '{seen[0]['text']}' for {time.monotonic() - t0:.1f} s, "
                  f"{len(black)} distinct picture(s) while covered (1 = stayed black), new face shown: {not seen[-1]['ov']}")
            await asyncio.sleep(1)
            shot = await call("Page.captureScreenshot", format="jpeg", quality=70)
            import base64
            open("/opt/tutor/logs/page_test_switched.jpg", "wb").write(base64.b64decode(shot["data"]))
            await ev("document.getElementById('call').click(); 1")
            shot = await call("Page.captureScreenshot", format="jpeg", quality=70)
            import base64
            open("/opt/tutor/logs/page_test.jpg", "wb").write(base64.b64decode(shot["data"]))
            print("page errors:", errors or "none")
    finally:
        chrome.terminate()

asyncio.run(main())
