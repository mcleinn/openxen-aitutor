#!/opt/tutor/workers/tts_qwen/.venv/bin/python
"""Design a new tutor voice and register it in /opt/tutor/voices/<id>/.

    /opt/tutor/voices/make_voice.py "<description>" <id> [--gender female|male] [--name Name] [--age 35]

1. Design: Qwen3-TTS VoiceDesign reads a fixed reference text in the primary language (German by default) from the
   description; several candidates with fixed seeds (a run is reproducible). Kept: candidates that whisper-small
   understands and whose pitch fits the gender, preferring an even pitch.
2. Clone across languages: the Base model (the one the worker runs) reads the English reference text in the voice
   of each kept candidate, several samples each; the one closest in pitch that is understood correctly becomes the
   English reference. Both references are then the same speaker (separately designed English and German clips were
   measurably different speakers), and German stays native (an English design cloned into German had ~2x the
   German word error rate).
3. Probe: every candidate pair speaks 32 short clauses and sentences through the worker's own fast generation loop;
   the pair with the steadiest pitch from utterance to utterance wins, and its median pitch per language is stored
   as the voice's reference pitch (used by the worker's start-of-utterance check).
4. Writes ref_de.wav, ref_en.wav, voice.json (description, transcripts, scores) and candidates/ (all clips).

The worker loads voices at start-up, i.e. the next call uses the new voice. Needs ~7 GB free VRAM (one model at a
time; waits if the GPU is busy) and takes about 3-4 minutes.
"""
import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata

os.environ.setdefault("HF_HOME", "/opt/tutor/models")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
WORKER_DIR = "/opt/tutor/workers/tts_qwen"
sys.path.insert(0, WORKER_DIR)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import pitch  # noqa: E402  (worker's numpy pitch tracker)

VOICES_DIR = os.path.dirname(os.path.abspath(__file__))
DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
PRESET_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

# Reference texts: calm tutor register, ~8-10 s. The clone copies the reference's speaker, pitch and manner, so a
# relaxed, friendly, evenly paced reading is what every reply will sound like.
REF_TEXT = {
    "en": "Hi, I'm glad you're here. Today we'll take it step by step, and if anything is unclear, "
          "just ask me. There are no silly questions.",
    "de": "Hallo, schön, dass du da bist. Heute gehen wir alles Schritt für Schritt durch, und wenn etwas "
          "unklar ist, frag mich einfach. Es gibt keine dummen Fragen.",
}
LANG_NAME = {"en": "English", "de": "German"}
LANG_HINT = {
    "en": " Native English speaker with a neutral accent. Conversational and unaffected, not performative: calm, even "
          "pace and a steady, relaxed pitch.",
    "de": " Muttersprachler, akzentfreies Hochdeutsch. Gesprächig und unaufgeregt, nicht gespielt: ruhiges, "
          "gleichmäßiges Tempo und eine entspannte, gleichbleibende Stimmlage.",
}
F0_RANGE = {"male": (85, 160), "female": (165, 270)}  # plausible median speaking pitch (Hz)
PROBE = {  # not the evaluation sentences; short first clauses are where pitch jumps were worst
    "en": ["Oh, interesting,", "Right,", "Good question,", "So,", "Exactly,", "Let me think,", "Nice,", "Okay,",
           "We can solve this in two small steps.", "Can you tell me what you already know about it?",
           "That's almost right, just check the last digit again.", "A triangle always has three corners.",
           "Let's read the text together first.", "You did really well today.",
           "Remember, practice makes it easier every time.", "What do you think happens next?"],
    "de": ["Oh, interessant,", "Richtig,", "Gute Frage,", "Also,", "Genau,", "Lass mich überlegen,", "Schön,",
           "Okay,", "Das können wir in zwei kleinen Schritten lösen.", "Was weißt du denn schon darüber?",
           "Fast richtig, schau dir die letzte Ziffer noch einmal an.", "Ein Dreieck hat immer drei Ecken.",
           "Lass uns den Text zuerst zusammen lesen.", "Das hast du heute wirklich gut gemacht.",
           "Denk dran, mit Übung wird es jedes Mal leichter.", "Was glaubst du, passiert als Nächstes?"],
}


def log(*a):
    print(f"[make_voice {time.strftime('%H:%M:%S')}]", *a, flush=True)


def wait_for_vram(gb):
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split(",")
        free_gb = (int(out[0]) - int(out[1])) / 1024
        if free_gb >= gb:
            return
        log(f"only {free_gb:.1f} GB VRAM free, need {gb}; waiting 30 s")
        time.sleep(30)


def release():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def trim(wav, sr, lead=0.05):
    """Cut leading/trailing silence. The end is cut right at the last speech sound: the clone continues after
    the reference, and a pause at its end makes the worker's utterances start with a longer pause."""
    hop = sr // 100
    r = np.sqrt((wav[:len(wav) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    on = np.nonzero(r > r.max() * 10 ** (-35 / 20))[0]
    a, b = max(0, on[0] * hop - int(lead * sr)), min(len(wav), (on[-1] + 1) * hop)
    w = wav[a:b].astype(np.float32).copy()
    f = int(0.005 * sr)
    w[:f] *= np.linspace(0, 1, f)
    w[-f:] *= np.linspace(1, 0, f)
    return w


def semitone_spread(wav, sr):
    f = pitch.f0_track(wav, sr)
    return float(np.std(12 * np.log2(f))) if len(f) > 10 else 99.0


def _norm(s):
    s = unicodedata.normalize("NFKC", s.lower())
    return re.sub(r"[^\w\s']", " ", s).split()


def wer(ref, hyp):
    a, b = _norm(ref), _norm(hyp)
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1] / max(len(a), 1)


class Asr:
    def __init__(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained("openai/whisper-small")
        self.m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small",
                                                                 dtype=torch.float16).cuda().eval()

    def __call__(self, wav, sr, lang):
        import librosa
        y = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
        x = self.proc(y, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        with torch.inference_mode():
            ids = self.m.generate(x, language=lang, task="transcribe")
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0]


def synth(eng, voice, text, lang, seed):
    torch.manual_seed(seed)
    out = []
    eng._synth_blocking(text, lang, "", voice, emit=out.append, epoch=None)
    return np.frombuffer(b"".join(out), np.int16).astype(np.float32) / 32768


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("description", help='e.g. "A German woman in her early thirties, warm, calm, clear voice"')
    ap.add_argument("id", help="voice id, lowercase letters/digits/_ (what a synth request's `voice` names)")
    ap.add_argument("--gender", choices=["female", "male"], help="default: guessed from the description")
    ap.add_argument("--name", default="", help="display name (default: id capitalised)")
    ap.add_argument("--age", type=int, default=0)
    ap.add_argument("--aliases", default="", help="comma-separated other names that select this voice")
    ap.add_argument("--primary", choices=["de", "en"], default="",
                    help="language the voice is designed in (default de; en with --preset); the other is cloned")
    ap.add_argument("--preset", default="", help="instead of designing: take reference clips from this "
                    "CustomVoice preset speaker (e.g. aiden), to keep a preset voice the user liked")
    ap.add_argument("--candidates", type=int, default=6, help="designed clips (default 6)")
    ap.add_argument("--finalists", type=int, default=3, help="candidate pairs probed for stability (default 3)")
    ap.add_argument("--default", action="store_true", help="make this the worker's default voice")
    ap.add_argument("--force", action="store_true", help="overwrite an existing voice folder")
    a = ap.parse_args()

    vid = a.id.lower()
    if not re.fullmatch(r"[a-z0-9_]+", vid):
        sys.exit("id must be lowercase letters, digits or _")
    out = os.path.join(VOICES_DIR, vid)
    if os.path.exists(os.path.join(out, "voice.json")) and not a.force:
        sys.exit(f"{out} exists (use --force to replace it)")
    gender = a.gender or ("female" if re.search(r"\b(woman|female|girl|lady)\b", a.description, re.I) else
                          "male" if re.search(r"\b(man|male|boy|guy)\b", a.description, re.I) else None)
    if gender is None:
        sys.exit("cannot tell the gender from the description; pass --gender")
    P = a.primary or ("en" if a.preset else "de")
    Q = "en" if P == "de" else "de"
    work = os.path.join(out, "candidates")
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    t_start = time.time()
    instruct = a.description.strip().rstrip(".") + "." + LANG_HINT[P]

    # ---- 1. design
    from qwen_tts import Qwen3TTSModel
    wait_for_vram(7)
    model_id = PRESET_MODEL if a.preset else DESIGN_MODEL
    log(f"loading {model_id}")
    design = Qwen3TTSModel.from_pretrained(model_id, device_map="cuda:0", dtype=torch.bfloat16,
                                           attn_implementation="sdpa")
    cands = []
    for i in range(a.candidates):
        torch.manual_seed(1000 + i)
        if a.preset:
            wavs, sr = design.generate_custom_voice(text=REF_TEXT[P], language=LANG_NAME[P], speaker=a.preset)
        else:
            wavs, sr = design.generate_voice_design(text=REF_TEXT[P], language=LANG_NAME[P], instruct=instruct)
        w = trim(wavs[0], sr)
        fn = os.path.join(work, f"design_{P}_{i}.wav")
        sf.write(fn, w, sr)
        cands.append(dict(wav=fn, seed=1000 + i, dur=len(w) / sr, f0=pitch.median_f0(w, sr),
                          spread=semitone_spread(w, sr)))
    design = None
    release()
    asr = Asr()
    lo, hi = F0_RANGE[gender]
    for c in cands:
        w, sr = sf.read(c["wav"], dtype="float32")
        c["hyp"] = asr(w, sr, P)
        c["wer"] = wer(REF_TEXT[P], c["hyp"])
        c["ok"] = c["wer"] <= 0.10 and lo <= c["f0"] <= hi and 5.0 <= c["dur"] <= 16.0
    for i, c in enumerate(cands):
        log(f"  design {P}_{i}: f0={c['f0']:.0f}Hz spread={c['spread']:.1f}st wer={c['wer']:.2f} "
            f"dur={c['dur']:.1f}s {'ok' if c['ok'] else 'rejected'}")
    pool = sorted([c for c in cands if c["ok"]] or cands, key=lambda c: (not c["ok"], c["spread"]))[:a.finalists]

    # ---- 2. clone into the other language with the worker's engine
    tmp = tempfile.mkdtemp(prefix="make_voice_", dir=work)
    for k, c in enumerate(pool):
        d = os.path.join(tmp, f"p{k}")
        os.makedirs(d)
        shutil.copy(c["wav"], os.path.join(d, f"ref_{P}.wav"))
        with open(os.path.join(d, "voice.json"), "w") as f:
            json.dump({"refs": {P: {"wav": f"ref_{P}.wav", "text": REF_TEXT[P]}}}, f)
    W = importlib.import_module(os.environ.get("TTS_WORKER_MODULE", "worker"))
    W.VOICES_DIR, W.DEFAULT_VOICE = tmp, "p0"
    W.PITCH_GATE = None  # raw model behaviour for clips and probe
    wait_for_vram(6)
    eng = W.Engine()
    eng.load()
    pairs = []
    for k, c in enumerate(pool):
        best = None
        for s in range(6):
            w = trim(synth(eng, f"p{k}", REF_TEXT[Q], Q, s), 24000)
            fn = os.path.join(work, f"clone_{Q}_from_{P}{cands.index(c)}_{s}.wav")
            sf.write(fn, w, 24000)
            e = wer(REF_TEXT[Q], asr(w, 24000, Q))
            f0 = pitch.median_f0(w, 24000)
            score = e * 5 + abs(np.log(f0 / c["f0"])) + 0.05 * semitone_spread(w, 24000)
            if 5.0 <= len(w) / 24000 <= 16.0 and (best is None or score < best[0]):
                best = (score, fn, e, f0)
        if best is None:
            continue
        pairs.append(dict(k=k, prim=c, sec_wav=best[1], sec_wer=best[2], sec_f0=best[3]))
        log(f"  pair {k}: {os.path.basename(c['wav'])} + {os.path.basename(best[1])} "
            f"(f0 {c['f0']:.0f}/{best[3]:.0f} Hz, {Q} wer {best[2]:.2f})")
    asr = None
    release()

    # ---- 3. probe stability
    for p in pairs:
        d = os.path.join(tmp, f"p{p['k']}")
        shutil.copy(p["sec_wav"], os.path.join(d, f"ref_{Q}.wav"))
        cfg = {"refs": {P: {"wav": f"ref_{P}.wav", "text": REF_TEXT[P]}, Q: {"wav": f"ref_{Q}.wav", "text": REF_TEXT[Q]}}}
        eng.prompts[f"pair{p['k']}"] = eng.build_voice(d, cfg)
        eng.voices = sorted(eng.prompts)
        p["f0s"] = {}
        for lang in (P, Q):
            p["f0s"][lang] = [pitch.median_f0(synth(eng, f"pair{p['k']}", t, lang, 100 + j), 24000)
                              for j, t in enumerate(PROBE[lang])]
        stats = {}
        for lang, f in p["f0s"].items():
            f = np.array([x for x in f if x == x])
            med = float(np.median(f))
            stats[lang] = dict(f0_median_hz=round(med, 1), f0_spread_pct=round(float(f.std() / f.mean() * 100), 1),
                               high_pct=round(float(np.mean(f > 1.25 * med) * 100), 1))
        p["stats"] = stats
        p["score"] = sum(s["f0_spread_pct"] + 0.5 * s["high_pct"] for s in stats.values())
        log(f"  probe pair {p['k']}: " + "  ".join(f"{lang} median {s['f0_median_hz']:.0f} Hz spread "
                                                   f"{s['f0_spread_pct']}% high {s['high_pct']}%"
                                                   for lang, s in stats.items()))
    if not pairs:
        sys.exit("no usable candidate; try another description")
    best = min(pairs, key=lambda p: p["score"])
    c = best["prim"]
    for f in os.listdir(out):
        if f.startswith("ref_") and f.endswith(".wav"):
            os.remove(os.path.join(out, f))
    shutil.copy(c["wav"], os.path.join(out, f"ref_{P}.wav"))
    shutil.copy(best["sec_wav"], os.path.join(out, f"ref_{Q}.wav"))
    shutil.rmtree(tmp, ignore_errors=True)
    cfg = dict(id=vid, name=a.name or vid.capitalize(), gender=gender, age=a.age or None,
               description=a.description, aliases=[x.strip().lower() for x in a.aliases.split(",") if x.strip()],
               refs={lang: dict(wav=f"ref_{lang}.wav", text=REF_TEXT[lang]) for lang in ("en", "de")},
               f0_hz={lang: s["f0_median_hz"] for lang, s in best["stats"].items()},
               made=dict(design_model=model_id, preset=a.preset or None, design_language=P,
                         instruct=None if a.preset else instruct, design_seed=c["seed"],
                         design_wer=round(c["wer"], 3), cloned_language=Q, clone_wer=round(best["sec_wer"], 3),
                         clone_clip=os.path.basename(best["sec_wav"]), probe=best["stats"],
                         created=time.strftime("%Y-%m-%d %H:%M")))
    with open(os.path.join(out, "voice.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    if a.default:
        with open(os.path.join(VOICES_DIR, "default.txt"), "w") as f:
            f.write(vid + "\n")
    log(f"chose pair {best['k']}; wrote {out} in {time.time() - t_start:.0f}s. Listen to ref_de.wav / ref_en.wav "
        f"(all candidates are in candidates/). The next call's TTS worker offers voice '{vid}'.")


if __name__ == "__main__":
    main()
