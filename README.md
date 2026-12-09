# OpenXen AI Tutor

## Shared GPU with Basalt (2026-12-07; deployed)

The work LLM (Basalt/Qwen4 or Ollama) and the hobby tutor use the GPU at different times.
Tutor startup asks the private gateway (`172.28.240.1:11436`) to reclaim idle LLM models
and admit its load. Pending LLM requests or an LLM calendar reservation refuse admission.
An LLM arriving during tutor startup waits for it to finish, then calls the loopback-only
`POST /internal/yield` to close the call and release speech/TTS/avatar workers before loading.
The existing watchdog also sees models from both engines via combined `/api/ps`.
The conversational brain remains Claude Code; this changes GPU coordination, not that brain.
See [/opt/dashboard/monitoring/docs/BASALT.md](/opt/dashboard/monitoring/docs/BASALT.md)
for deployment status, monitoring, operation and rollback. The VM allocation is unchanged.

GPU release joins the speech listener before dropping model references and trims freed
CPU heap memory as well as clearing CUDA cache. A real non-recorded, non-speaking
speech/TTS/FlashHead call successfully reclaimed idle Qwen4, then an incoming work request
closed the call and reloaded Qwen4 in 14.50 s. The earlier interrupted attempt and Proxmox
kernel clarification are recorded in the integration guide. Wait for the existing
60-second LLM yield hold before starting a fresh hobby call after a model transition.

An addition to the [OpenXen](https://github.com/mcleinn/openxen) project: a video-call tutor that teaches
playing an isomorphic microtonal keyboard. You talk to a photorealistic tutor in English or German; the tutor
works with the instrument while teaching.

**Related projects:**

- [openxen](https://github.com/mcleinn/openxen): the keyboard itself (module hardware, firmware, layouts) and the tutor MCP server
- [xentool](https://github.com/mcleinn/xentool): the program that plays it (and Exquis and Wooting controllers): notes, tuning, LEDs, and the API the tutor uses
- [openxen-aitutor](https://github.com/mcleinn/openxen-aitutor): a video-call tutor (MCP client) that teaches at the keyboard through openxen's tutor (MCP server) (this repository)
- [freexen](https://github.com/mcleinn/freexen): the predecessor, superseded by openxen + xentool; its case files are still useful

How it connects to OpenXen:

- **OpenXen MCP server.** The tutor reaches the keyboard through OpenXen's MCP server (`openxen-tutor`): it
  lights keys, hears what was played, looks up chords, scales and key shapes, and runs exercises.
- **Teaching skill.** How to teach is not built into this program. The tutor loads a skill file
  (`openxen-tutor`, in `~/.claude/skills/openxen-tutor/SKILL.md`) that describes teaching at the isomorphic
  microtonal keyboard: chords, inversions, progressions, fingerings and melodies in tunings such as 31 or 53
  notes per octave.

Both must be set up in the Claude Code configuration of the user who runs the tutor (see "Install"). Without
them the tutor still works as a general conversation tutor.

Everything except the tutor's brain runs on one local NVIDIA GPU: speech recognition, the cloned voice and the
talking face. The brain is the Claude Code CLI of the user running the service. The project also serves to
compare real-time avatar models.

Private test project, not hardened for the open internet: there is no login, so only expose it to people you
trust (see "Reach it from other devices").

## Install

Requirements:

- Linux x86-64 with an NVIDIA GPU and a current driver. Developed and tested only on Ubuntu 24.04 with an
  RTX 5090 (32 GB); a call needs about 14 GB of free video memory.
- Python 3.12 with `venv`, `git`, `curl`; `g++` only for AVTR-1.
- [Claude Code](https://claude.com/claude-code) installed and logged in for the user who runs the tutor.
- About 45 GB of disk (65 GB with AVTR-1).
- The repository at `/opt/tutor`: the workers use this path.

```
sudo mkdir /opt/tutor && sudo chown $USER /opt/tutor
git clone <this repository> /opt/tutor
/opt/tutor/scripts/install.sh              # tools, environments, models; about 35 GB of downloads
/opt/tutor/scripts/run.sh                  # then open http://127.0.0.1:8792/
```

`scripts/install.sh` needs no root, puts everything below `/opt/tutor` and can be run again after a failure.
It was assembled from the steps used on the development machine and has not yet been run from start to finish
on a clean one.

Optional parts:

- **AVTR-1 avatar** (reacts while you talk): accept the licence at https://huggingface.co/avaturn-live/avtr-1,
  log in with `HF_HOME=/opt/tutor/models workers/avatar_flashhead/.venv/bin/hf auth login`, then run
  `scripts/install.sh avtr1`. It builds TensorRT engines for your GPU, which takes about 20 minutes.
- **Run as a service:**
  ```
  sed "s/YOUR_USER/$USER/" deploy/tutor.service | sudo tee /etc/systemd/system/tutor.service
  sudo systemctl daemon-reload && sudo systemctl enable --now tutor
  ```
- **OpenXen keyboard:** add OpenXen's MCP server to Claude Code under the name `openxen-tutor`
  (`claude mcp add`, any scope) and put the skill file at `~/.claude/skills/openxen-tutor/SKILL.md`. The tutor
  finds both at the start of each call; nothing has to be configured here.
- **Settings** go into `/opt/tutor/local.env` (not in git), one `NAME=value` per line: `TUTOR_PORT` (8792),
  `TUTOR_MCP_SERVERS` (names of MCP servers from your Claude Code configuration the tutor may use),
  `TUTOR_MCP_FALLBACK` (`name=url`: a second address of a server, used when its own does not answer),
  `TUTOR_IDLE_RELEASE_S` (300), `TUTOR_NEED_VRAM_MB` (14000), `TUTOR_PARAKEET` (a local `.nemo` file).
- **Pictures of tutors:** `characters/` has two generated portraits (Emma, Kenji). Add your own image there or
  upload one on the page; `characters/personas.json` assigns names, voices and a speaking style.

### Reach it from other devices

Browsers only allow the microphone on `https` or `localhost`. The simplest way is Tailscale Serve, which gives
the machine an https address inside your own tailnet:

```
sudo tailscale serve --bg --set-path /tutor http://127.0.0.1:8792
```

The page works under any path prefix. Any other reverse proxy with a certificate works as well, as long as it
passes WebSockets through.

### Licences of the models

The models are downloaded from their publishers and are not part of this repository. Check their terms before
any use beyond private testing, in particular AVTR-1 (community licence, gated) and SoulX-FlashHead.

## How it works

```
browser ──WSS──> app/server.py (FastAPI, 127.0.0.1:8792)
  mic PCM 16k        ├─ app/asr.py   Silero VAD + Parakeet v3 (in the server process)
  <── audio + frames ├─ app/llm.py   Claude Code CLI, one persistent stream-json process per call
                     ├─ workers/tts_qwen          Qwen3-TTS 1.7B Base, voice clone per tutor (voices/), streaming
                     └─ workers/avatar_<name>     one avatar model at a time
```

- A turn: VAD hears 350 ms of silence → Parakeet text → Claude streams → each finished sentence goes to
  the TTS → TTS audio goes to the avatar worker → every frame comes back and is sent to the browser
  together with its 40 ms of audio.
- The browser plays the audio in an AudioWorklet and shows a frame when the audio clock reaches it, so
  lips and sound cannot drift. Transport is one WebSocket (no WebRTC, no extra ports).
- Speaking while the tutor talks interrupts it (toggle on the page; use headphones if it hears itself).
- Workers are separate processes with their own `uv` environments, talking over Unix sockets in
  `run/`; the framing and message list are at the top of `workers/protocol.py`.
- The brain is the logged-in `claude` CLI of the user running the service (default model Fable,
  switchable on the page). Claude starts each reply with `<de>`/`<en>` and may put a mood like `[warm]`
  before a sentence (the Base voice model ignores style instructions).
- Tools for the brain: the `Skill` tool (skills in `~/.claude/skills`) and the MCP servers named in
  `TUTOR_MCP_SERVERS` (default `openxen-tutor`), looked up in `~/.claude.json` under any scope and written to
  `run/llm/mcp.json` at call start. No other built-in tools. Text written before a tool call is spoken first.
- A reply that uses tools is spoken in pieces (`Call.next_segment`): what was said before a tool call is
  finished as its own piece so the avatar plays it out and idles naturally while the tool runs. If the tool
  keeps the tutor silent for 2 s, a short phrase from `FILLERS` is spoken (at most two per reply; none while
  `listen`, `run_exercise` or `demo` wait for the player).
- Only recognised words interrupt: at 0.8 s of sound the audio so far is transcribed and needs two words
  (`asr.Listener`); syllable-only results ("mm") are dropped; while a waiting tool runs, three words are needed.
- GPU house rule "LLMs first": a call will not start while an Ollama model fills the GPU (the page offers
  to unload it), and it ends if Ollama loads a model. The GPU is released 5 minutes after a call.

## Test without a browser

```
app/.venv/bin/python scripts/ws_test.py --avatar flashhead --text "Hello, who are you?"
```

`scripts/ws_test.py` plays the browser's role (typed text or a 16 kHz WAV as microphone), prints the
per-stage timings and writes `logs/ws_test.wav` / `logs/ws_test.mp4`. `scripts/interrupt_test.py` and
`scripts/page_test.py` (headless Chrome) test interruption and the page.

## Tutors

`characters/personas.json` lists the tutors: name, gender, voice, picture and a line on how they speak. Any
other image in `characters/` (for example an upload from the page) is offered as its own tutor with the default
voice. "Voice: Match tutor" uses the voice from the file; picking a voice on the page overrides it. Clara and
David are listed but their pictures are not in git; they appear once `clara.png` / `david.png` exist.

Each tutor has its own voice in `voices/<id>/` (reference clips in German and English of one speaker, cloned by the
Qwen3-TTS Base model for every sentence); `voices/README.md` explains how to add one (`voices/make_voice.py`).

## Call records

Every call is written to `logs/calls/<id>.jsonl` (format at the top of `app/calllog.py`): what was said, asides,
interruptions, each tool call with its input and result, bridging phrases, per-turn timings, settings changes.
Writing happens on a background thread; the call only queues the lines. The page's "Recents" panel lists the
calls (`/api/calls`), shows a conversation (`/api/calls/<id>`), deletes one, and continues one: the start message
carries `resume: <id>` and the earlier conversation goes into the tutor's prompt. Test clients send
`nolog: true` (`ws_test.py --log` keeps a record; the page skips it with `?nolog=1`).

## Measurements

Every turn is appended to `logs/turns.csv` (download link on the page): time after the end of speech
until text, first Claude words, first audio, first frame, first sound in the browser, and avatar speed.

## Avatars

| Avatar | Notes |
|---|---|
| SoulX-FlashHead Lite | Most photorealistic. Generates in chunks, so the voice model must run well ahead of real time (`workers/tts_qwen`). Has the "busy" pose: the tutor looks down while a tool runs. |
| AVTR-1 | First speech frame about 160 ms after the audio; reacts to the user's microphone audio while listening. Needs TensorRT 10.16 on RTX 50-series cards (10.12 produces broken frames). Gated weights. |
