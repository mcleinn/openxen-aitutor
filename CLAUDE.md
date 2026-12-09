# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

OpenXen AI Tutor: a video-call tutor (local speech recognition, cloned voice, talking face on one NVIDIA GPU)
whose brain is the logged-in Claude Code CLI. It teaches the OpenXen microtonal keyboard through the
`openxen-tutor` MCP server and skill. README.md is the full reference; this file covers what you need to work on it.

## Commands

There is no build step, linter or unit-test suite. Tests are scripts that talk to the running service.

```
scripts/install.sh                      # environments + models (idempotent); `install.sh avtr1` for AVTR-1
scripts/run.sh                          # run the orchestrator in the foreground (127.0.0.1:8792)
sudo -n systemctl restart tutor         # the deployed service (deploy/tutor.service)
journalctl -u tutor -f                  # orchestrator log; workers log to logs/<worker>.log

# end-to-end, against the running server (run with app/.venv/bin/python)
app/.venv/bin/python scripts/ws_test.py --avatar flashhead --text "Hello, who are you?"
app/.venv/bin/python scripts/ws_test.py --wav some16k.wav          # tests VAD + ASR too
app/.venv/bin/python scripts/interrupt_test.py <avatar> <tutor> <wav>
app/.venv/bin/python scripts/page_test.py flashhead emma           # headless Chrome, real page

scripts/bundle_call.py [call id]        # zip a call (transcript, tool calls, mic audio) to logs/exports/; default: latest

# one worker on its own (start its worker.py first, from its folder, with its own .venv)
cd workers/tts_qwen && .venv/bin/python worker.py   # then .venv/bin/python test_worker.py
```

Every Python environment is separate and built with `uv` (`.tools/` holds uv and ffmpeg): `app/.venv`,
`workers/<name>/.venv`, `workers/landmarks/.venv`. Always use the matching `.venv/bin/python`. Do not run
`uv sync` in `workers/avatar_flashhead`.

## Operating rules for this machine

- **Basalt/GPU coordination (2026-12-07, deployed):** read
  `/opt/dashboard/monitoring/docs/BASALT.md` for current deployment status. Tutor startup
  admission and model visibility go through `172.28.240.1:11436`, not direct Ollama.
  Keep the startup lease around the whole initial load; the private `/internal/yield`
  endpoint must confirm worker release before an LLM can load. The work LLM and tutor
  are mutually exclusive; do not add RAM parking or concurrent VRAM sharing.
  Release joins the listener and trims the CPU heap; do not remove those teardown steps.
  A real speech/TTS/FlashHead -> Qwen4 hand-over passed after the reduced-memory profile.
  The owner clarified that the earlier kernel upgrade was on the Proxmox host.

- The service may be in use for a live call. Before restarting it or running a test (the test scripts take over
  the current call), check for an open connection: `ss -tn state established '( sport = :8792 )'`.
- `app/static/` is served from disk: page changes go live on reload without a restart; Python changes need one.
- Test clients send `nolog: true`; delete only call records you created yourself in `logs/calls/`.
- Secrets that must never be printed or committed: `models/token` (Hugging Face), `run/llm/mcp.json` and
  `~/.claude.json` (MCP bearer token), `local.env`. The repository is public.

## Architecture

```
browser ──WS──> app/server.py (FastAPI, one process)
                 ├─ app/asr.py     Silero VAD + Parakeet v3, in-process
                 ├─ app/llm.py     persistent `claude -p` stream-json process per call
                 ├─ workers/tts_qwen         Qwen3-TTS Base, voice clone from voices/<id>/
                 └─ workers/avatar_<name>    flashhead | avtr1, one loaded at a time
```

- **One WebSocket per call** (`ws_endpoint` → `Call` in `server.py`). Only one call at a time; a new
  connection takes over. The browser plays audio in an AudioWorklet and draws each JPEG frame when the audio
  clock reaches it, so lip sync is done client-side from frame indices.
- **Workers** are separate processes in their own environments, spawned on demand by `Worker`/`Hub` and talking
  over Unix sockets in `run/`. The framing and the full message list (TTS and avatar ops/events) are documented
  at the top of `workers/protocol.py`, which is stdlib-only so every environment can import it. A new avatar
  backend implements that protocol and is registered in `AVATARS` in `server.py`.
- **Turn pipeline**: VAD end of speech → Parakeet text → Claude streams text → split at sentence ends (first
  piece may end at a clause) → TTS → avatar → frame + 40 ms audio slice to the browser. Replies start with
  `<de>`/`<en>` and may carry `[mood]` tags (`LANG_TAG`, `MOOD_TAG`).
- **Tool use mid-reply**: text before a tool call is spoken as its own segment (`Call.next_segment`); FlashHead
  switches to the "busy" pose while a tool runs; after 2 s of silence a phrase from `FILLERS` is spoken, except
  for the tools in `WAIT_TOOLS`, which wait for the player.
- **Interruption** needs recognised words, not just sound (`asr.Listener`; `NOISE`/`BACKCHANNEL` sets).
- **Brain** (`app/llm.py`): the CLI runs with only the `Skill` tool plus the MCP servers named in
  `TUTOR_MCP_SERVERS` (default `openxen-tutor`), copied from `~/.claude.json` into `run/llm/mcp.json` at call
  start. The CLI waits for every configured MCP server before answering, so `mcp_file()` leaves out servers that
  do not accept a TCP connection (`UNREACHABLE`), after trying a second address from `TUTOR_MCP_FALLBACK`; `Call.keyboard_prompt()` then switches to
  `NO_KEYBOARD_PROMPT`, in which the tutor stays in the scene and says the instrument has a technical problem.
  Teaching behaviour lives in the skill (`~/.claude/skills/openxen-tutor/SKILL.md`), not in this code.
- **System prompt** is assembled per call in `Call.system_prompt()`: `SYSTEM_PROMPT` + persona from
  `characters/personas.json` + language rules + keyboard prompt, and for continued calls the earlier
  conversation (`calllog.history()`) and the exact instrument settings used before (`calllog.settings()`), so
  the tutor can reuse "the drone from last night" exactly.
- **Call records**: `logs/calls/<id>.jsonl`, format documented at the top of `app/calllog.py`, written on a
  background thread. Resuming a call sends `resume: <id>`; `calllog.chain()` follows earlier continuations.
  Per-turn timings go to `logs/turns.csv`.
- **Microphone recordings**: `logs/calls/<id>.mic.wav` holds the whole mic stream of a call, including while
  muted, for tuning voice-vs-instrument detection. The total is capped (`TUTOR_MIC_KEEP_GB`, oldest deleted)
  and recording stops below 20 GB free disk. Utterances heard while the instrument sounded also go to
  `logs/heard/`; `user`/`aside` lines carry the recogniser's word confidence (`conf`). While the instrument
  sounds (`Call.music()`), utterances are filtered by word count, confidence and whether the tutor just spoke.
- **GPU rule "LLMs first"**: a call won't start while an Ollama model fills the GPU, ends if Ollama loads one
  (`watchdog`), and workers are released `TUTOR_IDLE_RELEASE_S` after a call.
- Paths assume the checkout is at `/opt/tutor` (`TUTOR_ROOT`); settings come from `/opt/tutor/local.env`.
