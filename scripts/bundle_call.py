#!/usr/bin/env python3
"""Bundle one call for evaluation: transcript, raw record, microphone recording and heard clips in one zip.

  scripts/bundle_call.py [call id]        default: the most recent call

Writes logs/exports/<id>.zip and prints its path. Standard library only.
"""
import json
import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALLS = os.path.join(ROOT, "logs", "calls")
HEARD = os.path.join(ROOT, "logs", "heard")
OUT = os.path.join(ROOT, "logs", "exports")

README = """Tutor call {cid}, {when}, {mins:.1f} min. Tutor {tutor}, brain {model}, avatar {avatar}.{cont}

transcript.txt   everything in order: what was said (user = speech recognition of the microphone), asides
                 (heard but not answered), interruptions, mute presses, and every MCP tool call with its full
                 input and result. Times are local clock time, plus minutes:seconds since the call started.
call.jsonl       the same as raw records; format at the top of app/calllog.py in the tutor repository.
mic.wav          the whole microphone stream, 16 kHz mono, including while muted. Second s of the file is
                 roughly +s in the transcript (it starts when the call starts).{nomic}
heard/*.wav      single utterances heard while the instrument was sounding; the number in the name is the
                 second of the call. conf = recogniser word confidence 0..1.

The MCP server's own log on the keyboard machine is not included.
"""


def transcript(ev):
    t0 = ev[0].get("ts", 0)
    out = []
    for e in ev:
        k = e["type"]
        if k == "timing":
            continue
        if k in ("user", "tutor", "aside"):
            line = f"{k}: {e.get('text', '')}"
            if "conf" in e:
                line += f"   [conf {e['conf']}]"
            if e.get("music"):
                line += "   [instrument sounding]"
            if e.get("audio"):
                line += f"   [audio heard/{e['audio']}]"
        elif k == "tool_call":
            line = f"TOOL CALL {e['name'].split('__')[-1]} {json.dumps(e.get('input'), ensure_ascii=False)}   (id {e['id']})"
        elif k == "tool_result":
            err = " ERROR" if e.get("error") else ""
            line = f"TOOL RESULT (id {e['id']}){err}: {json.dumps(e.get('content'), ensure_ascii=False)}"
        else:
            rest = {a: b for a, b in e.items() if a not in ("t", "type")}
            line = f"{k}: {json.dumps(rest, ensure_ascii=False)}"
        t = e["t"]
        clock = time.strftime("%H:%M:%S", time.localtime(t0 + t))
        out.append(f"{clock}  (+{int(t // 60):02d}:{t % 60:05.2f})  {line}")
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) > 1:
        cid = sys.argv[1]
    else:
        ids = sorted(f[:-6] for f in os.listdir(CALLS) if f.endswith(".jsonl"))
        if not ids:
            sys.exit("no calls in " + CALLS)
        cid = ids[-1]
    rec = os.path.join(CALLS, cid + ".jsonl")
    if not os.path.exists(rec):
        sys.exit("no call " + cid)
    ev = [json.loads(line) for line in open(rec, encoding="utf-8") if line.strip()]
    start = ev[0]
    mic = os.path.join(CALLS, cid + ".mic.wav")
    heard = sorted(f for f in os.listdir(HEARD) if f.startswith(cid + "-")) if os.path.isdir(HEARD) else []
    dur = next((e["dur"] for e in reversed(ev) if e["type"] == "end"), ev[-1]["t"])
    readme = README.format(
        cid=cid, when=time.strftime("%d %b %Y %H:%M", time.localtime(start.get("ts", 0))), mins=dur / 60,
        tutor=start.get("tutor", "?"), model=start.get("model", "?"), avatar=start.get("avatar") or "none",
        cont=f"\nIt continues call {start['continues']} (not included)." if start.get("continues") else "",
        nomic="" if os.path.exists(mic) else "\n                 (missing: this call has no recording)")
    os.makedirs(OUT, exist_ok=True)
    z = os.path.join(OUT, cid + ".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("README.txt", readme)
        f.writestr("transcript.txt", transcript(ev))
        f.write(rec, "call.jsonl")
        if os.path.exists(mic):
            f.write(mic, "mic.wav")
        for h in heard:
            f.write(os.path.join(HEARD, h), "heard/" + h)
    tools = sum(e["type"] == "tool_call" for e in ev)
    print(f"{z}  ({os.path.getsize(z) / 1e6:.0f} MB, {dur / 60:.0f} min, {tools} tool calls, {len(heard)} heard clips)")


if __name__ == "__main__":
    main()
