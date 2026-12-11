"""Probe: feed single phonemes (as ids) to the untuned Piper en_GB alba medium ONNX voice.

Run on spark:  .venv-a/bin/python probe.py
Writes wavs to probe/piper-untuned/<sid>_ls<scale>.wav and probe/piper-untuned/results.json
Convention fed: ^ _ <phoneme> _ $   (ids 1 0 <id> 0 2); multi-symbol sounds: ^ _ a _ b _ $
Nobody has judged whether the audio is the right sound. Whisper output is only a hint.
"""
import json, os, sys, wave
import numpy as np
import onnxruntime as ort
import librosa, soundfile as sf
import whisper

ROOT = os.path.expanduser("~/kamal/phonics-model")
VOICE = f"{ROOT}/voices/en/en_GB/alba/medium/en_GB-alba-medium.onnx"
CFG = VOICE + ".json"
OUT = f"{ROOT}/probe/piper-untuned"
os.makedirs(OUT, exist_ok=True)

# (sid, UK IPA) from PLAN section 3. Multi-codepoint IPA is tried first as one symbol,
# and if missing from the id map it is split into codepoints (noted in the table).
INVENTORY = [
 ("stop-p","p"),("stop-b","b"),("stop-t","t"),("stop-d","d"),("stop-ck","k"),("stop-g","ɡ"),
 ("stop-j","dʒ"),("digraph-ch","tʃ"),("cons-w","w"),("cons-y","j"),("extra-qu","kw"),("extra-x","ks"),
 ("cons-f","f"),("cons-s","s"),("digraph-sh","ʃ"),("digraph-th-quiet","θ"),("cons-v","v"),("cons-z","z"),
 ("digraph-th-voiced","ð"),("digraph-zh","ʒ"),("cons-h","h"),("cons-m","m"),("cons-n","n"),
 ("digraph-ng","ŋ"),("cons-l","l"),("cons-r","ɹ"),
 ("short-a","æ"),("short-e","e"),("short-i","ɪ"),("short-o","ɒ"),("short-u","ʌ"),("short-oo","ʊ"),
 ("long-a","eɪ"),("long-e","iː"),("long-i","aɪ"),("long-o","əʊ"),("long-oo","uː"),
 ("aw-au","ɔː"),("oi-oy","ɔɪ"),("ow-ou","aʊ"),("r-ar","ɑː"),("r-or","ɔː"),("r-er","ɜː"),
 ("r-ear","ɪə"),("r-air","eə"),("schwa","ə"),("r-ure","ʊə"),
]
SCALES = [1.0, 1.5, 2.5]

cfg = json.load(open(CFG, encoding="utf-8"))
idmap = cfg["phoneme_id_map"]
sr = cfg["audio"]["sample_rate"]
inf = cfg.get("inference", {})
noise_scale, noise_w = inf.get("noise_scale", 0.667), inf.get("noise_w", 0.8)
sess = ort.InferenceSession(VOICE, providers=["CPUExecutionProvider"])
in_names = [i.name for i in sess.get_inputs()]
print("onnx inputs:", [(i.name, i.type, i.shape) for i in sess.get_inputs()])
print("outputs:", [(o.name, o.shape) for o in sess.get_outputs()])

def to_ids(ipa):
    """Return (symbols_used, ids, note)."""
    note = ""
    if ipa in idmap:
        syms = [ipa]
    else:
        syms = list(ipa)
        note = "not one symbol in map; split to " + "+".join(syms)
    miss = [s for s in syms if s not in idmap]
    if miss:
        return syms, None, "MISSING from id map: " + ",".join(miss)
    ids = list(idmap["^"]) + list(idmap["_"])
    for s in syms:
        ids += list(idmap[s]) + list(idmap["_"])
    ids += list(idmap["$"])
    return syms, ids, note

def synth(ids, ls):
    feeds = {"input": np.array([ids], dtype=np.int64),
             "input_lengths": np.array([len(ids)], dtype=np.int64),
             "scales": np.array([noise_scale, ls, noise_w], dtype=np.float32)}
    if "sid" in in_names:
        feeds["sid"] = np.array([0], dtype=np.int64)
    out = sess.run(None, feeds)[0]
    return np.squeeze(out).astype(np.float32)

wm = {n: whisper.load_model(n, device="cpu") for n in ("tiny", "base")}
def hear(y):
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    # pad to at least 1 s of silence so whisper does not choke on very short input
    if len(y16) < 16000:
        y16 = np.pad(y16, (0, 16000 - len(y16)))
    res = {}
    for n, m in wm.items():
        r = m.transcribe(y16, language="en", fp16=False, temperature=0.0, condition_on_previous_text=False)
        res[n] = r["text"].strip()
    return res

rows = []
for sid, ipa in INVENTORY:
    syms, ids, note = to_ids(ipa)
    if ids is None:
        rows.append(dict(sid=sid, ipa=ipa, ids=None, note=note)); continue
    for ls in SCALES:
        try:
            y = synth(ids, ls)
        except Exception as e:
            rows.append(dict(sid=sid, ipa=ipa, ids=ids, ls=ls, note=f"ERROR {type(e).__name__}: {e}")); continue
        dur = len(y) / sr
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        path = f"{OUT}/{sid}_ls{ls}.wav"
        sf.write(path, y, sr, subtype="PCM_16")
        # whisper_norm = same audio peak-normalised to 0.9 (Piper output peaks are very low)
        # non-silent span (> -40 dB re peak)
        if len(y) and peak > 0:
            idx = np.where(np.abs(y) > peak * 0.01)[0]
            active = (idx[-1] - idx[0]) / sr if len(idx) else 0.0
        else:
            active = 0.0
        rows.append(dict(sid=sid, ipa=ipa, ids=ids, ls=ls, dur=round(dur, 3), active=round(active, 3),
                         peak=round(peak, 3), whisper=hear(y) if peak > 0 else {"tiny": "", "base": ""},
                         whisper_norm=hear(y / peak * 0.9) if peak > 0 else {"tiny": "", "base": ""}, note=note))
        print(sid, ls, rows[-1]["dur"], rows[-1]["peak"], rows[-1]["whisper"], flush=True)
json.dump(dict(sr=sr, noise_scale=noise_scale, noise_w=noise_w, rows=rows), open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1)
print("done")
