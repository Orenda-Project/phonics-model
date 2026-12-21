"""Gauntlet S (res/cutout) stage 4: SELECTION critic for cut-out candidates (builder side; the blind judge uses other tools).
teacher_tf5 verify + top-1, wav2vec2-lv-60 espeak phones (target heard, no vowel next to a consonant), tailvowel10 tail measure.
usage (sound-garden-listen venv, -I): cutout_score.py TAG [TAG...]  -> res/cutout/work/scored_<TAG>.jsonl ; with --live also scores the live takes to res/cutout/work/live_scored.json"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *        # Crit3, target_heard, has_vowel, EXP, S
import soundfile as sf, librosa
C = f"{S}/res/cutout"; HOLDT = "cons-m cons-n digraph-ng cons-l cons-r cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-zh digraph-th-voiced".split()
UNVT = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet"}
def tail(y, sid, sr=22050):     # logic of scripts/tailvowel10.py
    a = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; z = y[a[0]:a[-1] + 1]
    P = np.abs(librosa.stft(z, n_fft=512, hop_length=128)) ** 2; fr = librosa.fft_frequencies(sr=sr, n_fft=512)
    r = 10 * np.log10(P[(fr >= 300) & (fr <= 3000)].sum(0) / (P[fr < 300].sum(0) + P[fr > 3000].sum(0) + 2e-9) + 1e-9); n = len(r)
    if n < 8: return None
    return round(float(r[int(n * .7):].mean() - r[int(n * .3):int(n * .7)].mean()), 1)
def score(c, y, sid):
    ver, top1, p = c.tf5(y, sid); ph = c.phones(y); cons = sid in EXP
    return dict(t5=round(ver, 3), top1=top1, p=round(p, 3), phones=ph, heard=bool(target_heard(sid, ph)), vowel=bool(cons and has_vowel(ph)), tail_db=tail(y, sid) if sid in HOLDT else None)
if __name__ == "__main__":
    c = Crit3()
    if "--live" in sys.argv:
        out = {}
        for sid in c.sids[:47]:
            f = f"{S}/res/bake/Yg9_250fix_p228/best_clean/{sid}.wav"
            if os.path.exists(f): y, _ = sf.read(f, dtype="float32"); out[sid] = score(c, y, sid)
        json.dump(out, open(f"{C}/work/live_scored.json", "w"), indent=1, ensure_ascii=False)
    for tag in [a for a in sys.argv[1:] if not a.startswith("--")]:
        with open(f"{C}/work/scored_{tag}.jsonl", "w") as fo:
            for n, l in enumerate(open(f"{C}/work/cands_{tag}.jsonl")):
                r = json.loads(l); y, _ = sf.read(f"{C}/cand_{tag}/{r['sid']}/{r['id']}.wav", dtype="float32"); r.update(score(c, y, r["sid"])); fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                if n % 200 == 0: print(tag, n, flush=True)
    print("done")
