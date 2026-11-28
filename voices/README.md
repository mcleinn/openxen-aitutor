# Tutor voices

The TTS worker (`workers/tts_qwen`) runs **Qwen3-TTS 12Hz 1.7B Base** and clones every sentence from a fixed
reference clip of the tutor's voice, so all sentences and clauses of every reply come from the same speaker.
Each folder here is one voice:

```
<id>/voice.json     name, gender, age, description, aliases, transcripts, design + check scores
<id>/ref_en.wav     reference used for English requests (designed with Qwen3-TTS VoiceDesign)
<id>/ref_de.wav     reference used for German requests (same speaker, native German)
<id>/candidates/    all designed clips + clone-check samples (only for listening; safe to delete)
default.txt         voice used when a request names no voice or an unknown one
```

A synth request's `voice` selects a folder by id (or by one of its `aliases`; the old preset names
serena/vivian/ono_anna/sohee map to `clara`, ryan/aiden/dylan/eric/uncle_fu to `david`). The worker's `ready`
event lists the ids. `instruct` is ignored: the Base model has no style-instruction input.

## Add a voice

```
/opt/tutor/voices/make_voice.py "A Western European woman in her mid thirties, natural, casual, unaffected, warm voice; calm and conversational" emma --name Emma --age 35 --gender female
```

About 2-3 minutes, ~7 GB free VRAM (it waits while the GPU is busy; better not run it during a call). Steps:
1. VoiceDesign speaks a fixed reference text in German (`--primary en` for English) from the description, 6 seeds.
   Kept: clips whisper understands, pitch fitting the gender, evenest pitch first.
2. The Base model (the worker's own engine) reads the English reference text in each kept voice; the clip closest
   in pitch and understood correctly becomes the English reference. So both references are the same speaker
   (separately designed English/German clips measured as different speakers) and German stays native
   (an English design cloned into German doubled the German word error rate).
3. Each pair speaks 32 probe clauses/sentences; the pair with the steadiest pitch wins (spread printed per language).
4. Writes `ref_de.wav`, `ref_en.wav`, `voice.json` (incl. `f0_hz`), and `candidates/` (all clips, for listening).

Then set the tutor's `"voice": "<id>"` in `characters/personas.json`. The worker loads voices when it starts, i.e.
at the start of the next call. Listen to `ref_*.wav`; if you do not like it, rerun with another description and
`--force`.

Description tips: a casting note (gender, age, origin, timbre, manner). The script adds "native speaker,
conversational, not performative, steady pitch". Avoid "bright", "energetic", "excited": the reference's manner
is copied into every sentence, and users found enthusiastic voices "advertisy".

Own recording instead: put a clean 6-15 s mono WAV per language in the folder and write `voice.json` by hand
(`refs.<lang>.wav` and the exact transcript in `refs.<lang>.text`). A language without its own reference uses
the first one listed.

## Voices

| id | made from | description (VoiceDesign prompt) | median pitch de / en |
|---|---|---|---|
| clara | designed in German, English cloned | German woman around thirty, warm natural mid-range voice; calm, grounded, conversational, serious but friendly | 212 / 221 Hz |
| david | designed in German, English cloned | German man around thirty, warm natural relaxed baritone; calm, grounded, conversational, serious but friendly | 109 / 94 Hz |
| kenji | CustomVoice preset `aiden` clips (English), German cloned (`--preset aiden`) | kept close to aiden, which the user liked | 127 / 124 Hz |
| emma | designed in German, English cloned | Western European woman, mid thirties, native speaker; natural, casual, unaffected, warm mid-range; never bright or performative | 218 / 215 Hz |

`default.txt` = david. Aliases (old preset names): serena, vivian, ono_anna, sohee -> clara; ryan, aiden, dylan,
eric, uncle_fu -> david.

To keep a CustomVoice preset someone likes: `make_voice.py "<note>" <id> --preset <speaker> --gender male`
(needs the CustomVoice model in the HF cache, `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`).
