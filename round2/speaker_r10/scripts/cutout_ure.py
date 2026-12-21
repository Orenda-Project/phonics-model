"""Gauntlet S: r-ure candidates. p228 never says /ʊə/ (her "tour" is /tɔː/), so join her /ʊ/ to her /ə/: both from real recordings, gentle PSOLA only, 60 ms crossfade.
Pairs with close pitch are preferred. usage (.venv-h -I): cutout_ure.py [TAG=u1] -> res/cutout/cand_<TAG>/r-ure/, work/cands_<TAG>.jsonl (scored like any other candidate)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cutout_lib import *
import soundfile as sf, parselmouth
TAG = sys.argv[1] if len(sys.argv) > 1 else "u1"; rows = {"short-oo": [], "schwa": []}
for t in ("g1", "g2"):
    for l in open(f"{C}/work/scored_{t}.jsonl"):
        r = json.loads(l)
        if r["sid"] in rows and r["kind"] == "hold" and r["top1"] in (r["sid"], "short-u", "r-er"): rows[r["sid"]].append(r)
def core(r):
    y, _ = sf.read(f"{C}/src/{r['utt']}.wav", dtype="float32"); a = y[int(r["cs"] * SR):int(r["ce"] * SR)]; f0 = parselmouth.Sound(a.astype(np.float64), SR).to_pitch_ac(pitch_floor=100, pitch_ceiling=500).selected_array["frequency"]
    return a, float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0.0
top = {s: sorted({(r["utt"], r["k"]): r for r in sorted(rows[s], key=lambda r: r["t5"])}.values(), key=lambda r: -r["t5"] - 2 * (r["ce"] - r["cs"]))[:6] for s in rows}
os.makedirs(f"{C}/cand_{TAG}/r-ure", exist_ok=True); fo = open(f"{C}/work/cands_{TAG}.jsonl", "w"); n = 0
for ra in top["short-oo"]:
    a, fa = core(ra)
    for rb in top["schwa"]:
        b, fb = core(rb)
        if not fa or not fb or abs(12 * np.log2(fa / fb)) > 2.5: continue        # pitch step at the join under 2.5 semitones
        for da, dbb in ((0.14, 0.22), (0.18, 0.26), (0.12, 0.3)):
            Fa = float(np.clip(da / (len(a) / SR), 1, 3)); Fb = float(np.clip(dbb / (len(b) / SR), 1, 3))
            a2 = pstretch(a, Fa, "keep") if Fa > 1.05 else a; b2 = pstretch(b, Fb, "keep") if Fb > 1.05 else b; b2 = b2 * (np.sqrt(np.mean(a2 ** 2)) / (np.sqrt(np.mean(b2 ** 2)) + 1e-9)) * 0.85
            y = fade(xfade(a2, b2, 60), 25, 110); i = f"r-ure__{ra['utt']}_{ra['k']:03d}+{rb['utt']}_{rb['k']:03d}_{int(da * 100)}_{TAG}"
            sf.write(f"{C}/cand_{TAG}/r-ure/{i}.wav", pad(norm(y)), SR, subtype="PCM_16")
            fo.write(json.dumps(dict(id=i, sid="r-ure", tag=TAG, kind="joined short-oo + schwa", utt=[ra["utt"], rb["utt"]], k=0, word=[ra["word"], rb["word"]], sym="ʊ+ə", cs=None, ce=None, F=round(max(Fa, Fb), 2), dur=round(len(y) / SR, 3), prior=0.0, pitch="keep", prev="", next="", note="p228 never says this sound, so it is her short oo joined to her schwa"), ensure_ascii=False) + "\n"); n += 1
print("r-ure cands", n)
