"""Chaski isolated-phoneme crowd clips (CC BY 4.0): map IPA folders to our sound ids, strict cut, then the frozen listener must agree with the label.
Step 1 (this script, .venv-a): basic cut -> res/chaski_stage1.jsonl.   Step 2: score.sh on it.   Step 3: chaski_filter.py final -> res/chaski_keep.jsonl
Mapping (consonants only; vowels are not mapped: the clips are Spanish/Quechua-style vowels, not our English vowel sounds):
 x62 b->stop-b  x64 d->stop-d  x6b k->stop-ck  x74 t->stop-t  x6c l->cons-l  x6d m->cons-m  x6e n->cons-n  x73 s->cons-s  x68 h->cons-h  x6a j->cons-y  x77 w->cons-w
 x283 sh->digraph-sh  x02A8 (tɕ)->digraph-ch  x2A5 (dʑ)->stop-j.   NOT mapped (no English sound): x278 ɸ, x27d ɽ, x272 ɲ, x4bx77 Kw, and the nasal vowels.
 There is NO folder for g, th, ng, v, z, zh: the set cannot help those sounds."""
import os, sys, json, glob, numpy as np, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; B = f"{R}/data/kaggle/the-chaski-phoneme-project/wavs_only"
sys.path.insert(0, f"{R}/round2/speaker_r4/scripts")
MAP = {"x62": "stop-b", "x64": "stop-d", "x6b": "stop-ck", "x74": "stop-t", "x6c": "cons-l", "x6d": "cons-m", "x6e": "cons-n", "x73": "cons-s", "x68": "cons-h", "x6a": "cons-y", "x77": "cons-w", "x283": "digraph-sh", "x02A8": "digraph-ch", "x2A5": "stop-j"}
STOPLIKE = {"stop-b", "stop-d", "stop-ck", "stop-t", "stop-j", "digraph-ch"}
if len(sys.argv) > 1 and sys.argv[1] == "final":
    S = {}
    for l in open(f"{H}/res/s_chaski.jsonl"):
        r = json.loads(l); S[r["id"]] = r
    keep = []; import collections; c = collections.Counter(); tot = collections.Counter()
    for l in open(f"{H}/res/chaski_stage1.jsonl"):
        r = json.loads(l); tot[r["sid"]] += 1; s = S.get(r["row"] + "/" + r["sid"] + "/" + os.path.basename(r["path"]))
        if r["pass1"] and s and s["v4_top3"][0][0] == r["sid"]: keep.append(r); c[r["sid"]] += 1
    json.dump(keep, open(f"{H}/res/chaski_keep_list.json", "w")); print({k: f"{c[k]}/{tot[k]}" for k in sorted(tot)}, "kept", len(keep))
    sys.exit()
import quality as Q
from scipy.signal import resample_poly
os.makedirs(f"{H}/audio/chaski_crop", exist_ok=True); out = open(f"{H}/res/chaski_stage1.jsonl", "w"); n = 0
def first_run(y, sr, drop=35, gap=0.12):
    w = int(0.01 * sr); k = len(y) // w; lv = 20 * np.log10(np.sqrt((y[:k * w].reshape(k, w) ** 2).mean(1)) + 1e-9); act = lv > lv.max() - drop
    idx = np.where(act)[0]
    if len(idx) == 0: return None
    s0 = idx[0]; e0 = s0
    for i in idx[1:]:
        if i - e0 > gap / 0.01: break
        e0 = i
    return max(0, s0 * w - int(0.04 * sr)), min(len(y), (e0 + 1) * w + int(0.06 * sr))
for ipa, sid in MAP.items():
    for p in sorted(glob.glob(f"{B}/{ipa}/*.wav")):
        y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; m = {"row": "chaski", "sid": sid, "ipa": ipa, "src": p}
        pk = float(np.abs(y).max()); clip = float((np.abs(y) > 0.99).mean()); y22 = resample_poly(y, 22050, sr).astype(np.float32) if sr != 22050 else y
        fl, ed, hi, hn, h4 = Q.measure(y22); fr = first_run(y22, 22050)
        if fr is None: continue
        c = y22[fr[0]:fr[1]]; c = c / (np.abs(c).max() + 1e-9) * 0.8; adur = (fr[1] - fr[0]) / 22050 - 0.10
        cp = f"{H}/audio/chaski_crop/{os.path.basename(os.path.dirname(p))}_{os.path.basename(p)}"; sf.write(cp, c, 22050)
        m.update(path=cp, peak=pk, clip=clip, floor_db=fl, active_s=float(adur), sr=sr)
        lim = (0.04, 0.40) if sid in STOPLIKE else (0.25, 1.6)
        m["pass1"] = bool(pk > 0.02 and clip < 0.001 and fl < -35 and lim[0] <= adur <= lim[1])
        out.write(json.dumps(m) + "\n"); n += 1
out.close(); print(n, "mapped clips")
import collections; c = collections.Counter(); t = collections.Counter()
for l in open(f"{H}/res/chaski_stage1.jsonl"):
    r = json.loads(l); t[r["sid"]] += 1; c[r["sid"]] += r["pass1"]
print({k: f"{c[k]}/{t[k]}" for k in sorted(t)})
