"""Build the round-2 training set for the single Piper voice (Alice). venv-a on spark.
usage: build_train.py NAME [--sr 22050] [--min-rows 8] [--sentences N]
Rules: manifest (snapshot) rows with voice alice, method seedvc / seedvc_f0 (owner's setup), split role 'train' only (T1/T2/T2conv/val/calib/excl never),
no drift flags (relaxed to <=1 only if a sound would have fewer than 5 clips), voiced-class clips whose HNR fell more than 5 dB below their source dropped,
lead silence trimmed to 40 ms, tail to 60 ms, 5 ms fade in, 20 ms fade out, peak 0.9. Thin sounds repeated up to --min-rows rows."""
import json, os, sys, argparse, collections, hashlib, shutil, numpy as np, soundfile as sf, librosa, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measures import *
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--sr", type=int, default=22050); ap.add_argument("--min-rows", type=int, default=8)
ap.add_argument("--sentences", type=int, default=0); ap.add_argument("--ids", default="ids2.json"); ap.add_argument("--no-hnr-filter", action="store_true")
a = ap.parse_args()
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2/data"; SP = f"{R}/round2/speaker_piper"
OUT = f"{SP}/data/{a.name}"; os.makedirs(f"{OUT}/wavs", exist_ok=True)
man_snap = f"{SP}/data/manifest_snapshot.jsonl"; spl_snap = f"{SP}/data/splits_snapshot.json"
if not os.path.exists(man_snap): shutil.copy(f"{D2}/manifest.jsonl", man_snap); shutil.copy(f"{R}/round2/listener/splits.json", spl_snap)
rows = [json.loads(l) for l in open(man_snap)]; sp = json.load(open(spl_snap))["items"]; byid = {r["id"]: r for r in rows}
ids = json.load(open(f"{SP}/scripts/{a.ids}")); inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
VOICEDC = {"vowel", "continuant", "voiced_fricative", "stop_like"}
cand = [r for r in rows if r["voice"] == "alice" and r["method"] in ("seedvc", "seedvc_f0") and sp.get(r["id"], {}).get("role") == "train"]
def bad(r, lim): return (r.get("n_drift_flags", 0) or 0) > lim   # click_cut is informational (already cut), not a drift flag
keep = collections.defaultdict(list); dropped = []
for r in cand:
    if bad(r, 0): dropped.append((r["id"], "drift/flag")); continue
    keep[r["sid"]].append(r)
for sid in ids:                       # relax for thin sounds
    if len(keep[sid]) < 5:
        extra = [r for r in cand if r["sid"] == sid and r not in keep[sid] and not bad(r, 1)]
        keep[sid] += extra[: 5 - len(keep[sid])]
final = []; rep = []
for sid, L in keep.items():
    for r in L:
        y = load(f"{D2}/{r['path']}")
        src = byid.get(r["source_clip_id"])
        hs = measure(load(f"{D2}/{src['path']}"))["hnr_db"] if src else None; hc = measure(y)["hnr_db"]
        if not a.no_hnr_filter and hs is not None and inv[sid]["class"] in VOICEDC and hc < hs - 5 and len([x for x in L]) > 5:
            dropped.append((r["id"], f"hnr {hs:.1f}->{hc:.1f}")); continue
        s0, s1 = active_span(y, SR, -35.0)
        st = max(0, s0 - int(0.04 * SR)); en = min(len(y), s1 + int(0.06 * SR)); y = y[st:en].copy()
        fi, fo = int(.005 * SR), int(.02 * SR); y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo); y = y / (np.abs(y).max() + 1e-9) * 0.9
        if a.sr != SR: y = librosa.resample(y, orig_sr=SR, target_sr=a.sr)
        fn = r["id"].replace("/", "__") + ".wav"; sf.write(f"{OUT}/wavs/{fn}", y, a.sr, subtype="PCM_16")
        final.append({"file": fn, "sid": sid, "ids": ids[sid], "method": r["method"], "dur": len(y) / a.sr})
cnt = collections.Counter(x["sid"] for x in final)
with open(f"{OUT}/metadata.csv", "w") as f:
    for x in final:
        rep_n = max(1, int(np.ceil(a.min_rows / cnt[x["sid"]])))
        for k in range(rep_n): f.write(f"{x['file']}|{x['sid']}|{' '.join(map(str, x['ids']))}\n")
nsent = 0
if a.sentences:
    S = f"{SP}/sent"
    for l in list(open(f"{S}/sent_conv.jsonl"))[: a.sentences]:
        r = json.loads(l); shutil.copy(r["wav"], f"{OUT}/wavs/{r['id']}.wav")
        if a.sr != SR:
            y, s = sf.read(f"{OUT}/wavs/{r['id']}.wav"); sf.write(f"{OUT}/wavs/{r['id']}.wav", librosa.resample(y, orig_sr=s, target_sr=a.sr), a.sr)
        with open(f"{OUT}/metadata.csv", "a") as f: f.write(f"{r['id']}.wav|sentence|{' '.join(map(str, r['ids']))}\n"); nsent += 1
json.dump({"n_clips": len(final), "minutes": sum(x["dur"] for x in final) / 60, "per_sound": dict(cnt), "dropped": dropped, "sentences": nsent,
           "manifest_md5": hashlib.md5(open(man_snap, "rb").read()).hexdigest()}, open(f"{OUT}/build.json", "w"), indent=1)
print(a.name, len(final), "clips", round(sum(x["dur"] for x in final) / 60, 2), "min", "dropped", len(dropped), "sentences", nsent, "min per sound", min(cnt.values()), "sounds", len(cnt))
