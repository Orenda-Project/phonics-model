"""Step 7: write accepted clips (mono 22050 Hz 16-bit, peak -3 dBFS, 30 ms fades) + manifest.jsonl, using eval/gates.py measurements.
Loose filters: child-like pitch, noisy (level < 20 dB over floor), clear vowel-tail failures. All gate values are recorded.
usage: python s7_write.py ID ...  (appends to manifest.jsonl, rejects.jsonl; rewrites clips of that source)"""
import os, sys, json, csv, shutil
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/eval"))
import numpy as np, soundfile as sf
import gates, re, whisper, librosa
from s4_segment import phone_scores
from sidmap import arpa, dec_has
W = whisper.load_model("small.en", device="cuda", download_root=os.path.expanduser("~/kamal/phonics-model/whisper-cache"))
INTERJ = {"ah", "uh", "um", "mm", "hm", "hmm", "huh", "er", "eh", "oh", "ooh", "aw", "ow", "mmm", "ahh", "aah", "uhh", "ha", "ay", "ee", "oo", "ar", "or"}
def clip_check(x, sid):
    """clip-level re-check (the full-file Whisper pass drifts): Whisper small.en + phone recogniser on the clip alone. Returns (reason or None, heard text, phone string)."""
    pad = np.concatenate([np.zeros(4000, "float32"), x.astype("float32"), np.zeros(4000, "float32")])
    txt = W.transcribe(librosa.resample(pad, orig_sr=22050, target_sr=16000), language="en", temperature=0, fp16=True)["text"].strip().lower()
    toks = [t.strip(".,!?'\"-") for t in txt.split()]
    toks = [t for t in toks if t]
    dec = phone_scores(x.astype("float32")); ph = [d[0] for d in dec if d[0] != "ʔ"]
    bad = [t for t in toks if len(t) > 1 and t not in INTERJ and not re.fullmatch(r"(.)\1+h?", t) and not re.fullmatch(r"[bcdfghjklmnpqrstvwxyz]{1,2}(uh|ah|a|u|eh)h?", t) and (t in gates.LETTER_NAMES or arpa(t))]
    if len(toks) > 2: return "whisper_sentence", txt, " ".join(ph)
    if bad: return "whisper_word:" + ",".join(bad), txt, " ".join(ph)
    if len(ph) >= 4: return "many_phones", txt, " ".join(ph)
    if ph and not dec_has(dec, sid): return "phone_conflict", txt, " ".join(ph)  # recogniser hears other sounds and not the target
    return None, txt, " ".join(ph)
IPA = {r["sid"]: r["ipa_uk"] for r in csv.DictReader(open(os.path.expanduser("~/kamal/phonics-model/inventory/en.tsv")), delimiter="\t")}
for _f in ("manifest.jsonl", "rejects.jsonl"): open(_f, "a").close()
src = {r["id"]: r for r in csv.DictReader(open("sources.csv"))}
SR = 22050
for vid in sys.argv[1:]:
    r0 = src[vid]; spk = r0["speaker_id"]
    c = json.load(open(f"cands/{vid}.json")); y, _ = sf.read(f"audio/{vid}.wav", dtype="float32")
    for f in ("manifest.jsonl", "rejects.jsonl"):  # drop this source's old rows
        if os.path.exists(f):
            rows = [l for l in open(f) if json.loads(l).get("source") != vid]; open(f, "w").writelines(rows)
    shutil.rmtree(f"clips/{spk}/_{vid}", ignore_errors=True)
    os.makedirs(f"clips/{spk}", exist_ok=True)
    cnt = {}
    for rec in sorted(c["accepted"], key=lambda r: r["t0"]):
        sid = rec["sid"]; a = int(max(0, rec["t0"] - 0.04) * SR); b = int((rec["t1"] + 0.06) * SR)
        x = y[a:b].copy(); x = x / (np.abs(x).max() + 1e-9) * 10 ** (-3 / 20)
        n = int(0.03 * SR); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
        n_idx = len([f for f in os.listdir(f"clips/{spk}") if f.startswith(sid + "_")]) + 1
        path = f"clips/{spk}/{sid}_{n_idx}.wav"
        sf.write(path, x, SR, subtype="PCM_16")
        res = gates.run_gates(path, sid); gv = {g["gate"]: [g["passed"], g["value"]] for g in res}
        m = gates.measure(x)
        f0 = m["f0_in"][m["f0_in"] > 0]; f0m = float(np.median(f0)) if len(f0) else 0.0
        why, heard, phs = clip_check(x, sid)
        if why and sid in gates.NAME_IS_SOUND and why.startswith("whisper_word"): why = None
        if why is None and f0m > 380: why = "child_or_high_pitch"
        elif rec["level_db"] < 20: why = "noisy"
        elif sid in gates.FRIC_UNV and gv.get("6 no vowel tail", [True, 0])[0] is False and gv["6 no vowel tail"][1] > 0.6: why = "vowel_tail"
        elif sid in gates.FRIC_V and gv.get("6b frication in tail", [True])[0] is False and gv.get("6a buzz to the end", [True])[0] is False: why = "vowel_tail"
        elif gv["2d clipping"][0] is False: why = "clipped"
        row = {"path": path, "sid": sid, "ipa": IPA[sid], "spk": spk, "accent": r0["accent"], "source": vid, "start": round(rec["t0"], 2),
               "end": round(rec["t1"], 2), "duration": round(len(x) / SR, 3), "cues": rec["cues"], "f0_median": round(f0m), "heard": heard, "phones": phs, "level_db": round(rec["level_db"], 1),
               "gates": {k: v for k, v in gv.items() if v[0] is not None}, "tier": r0["tier"]}
        if why: row["why"] = why; os.remove(path); open("rejects.jsonl", "a").write(json.dumps(row) + "\n")
        else: open("manifest.jsonl", "a").write(json.dumps(row) + "\n")
    for k in ("check", "reject"):
        for rec in c[k]: open("rejects.jsonl", "a").write(json.dumps({"source": vid, "pile": k, **rec}) + "\n")
    print(vid, "written", sum(1 for l in open("manifest.jsonl") if json.loads(l)["source"] == vid))
