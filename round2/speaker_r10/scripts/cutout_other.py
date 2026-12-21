"""Gauntlet S: fallback candidates from OTHER VCTK speakers (CC BY 4.0) for sounds where p228 has few or poor instances.
Source = round2/vctk_cuts approved cut-outs (ear-reviewed classes). Female speakers only, English accent first. Gentle lengthening as in cutout_cut.py.
usage (.venv-h -I): cutout_other.py [PER_SOUND=25] [TAG=o1] -> res/cutout/cand_<TAG>/, res/cutout/work/cands_<TAG>.jsonl"""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cutout_lib import *
import soundfile as sf
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25; TAG = sys.argv[2] if len(sys.argv) > 2 else "o1"; FMAX = float(os.environ.get("FMAX", "2.0")); UMAX = float(os.environ.get("UMAX", "3"))
V = f"{R}/round2/vctk_cuts"; rows = collections.defaultdict(list)
for l in open(f"{V}/manifest_approved.jsonl"):
    r = json.loads(l)
    if r["gender"] == "F" and r["speaker"] != "vctk_p228": rows[r["sound"]].append(r)
fo = open(f"{C}/work/cands_{TAG}.jsonl", "w"); n = 0
for sid, L in rows.items():
    L.sort(key=lambda r: (r["accent"] == "English", r["cut_len_s"]), reverse=True); os.makedirs(f"{C}/cand_{TAG}/{sid}", exist_ok=True); per = collections.Counter(); k = 0
    for r in L:
        if k >= N: break
        if per[r["speaker"]] >= 3: continue
        f = f"{V}/wavs_approved/{r['file']}"
        if not os.path.exists(f): continue
        y, sr = sf.read(f, dtype="float32")
        if sr != SR: continue
        a = np.where(np.abs(y) > 0.01 * np.abs(y).max())[0]; y = y[a[0]:a[-1] + 1]; d = len(y) / SR; F = 1.0
        try:
            if sid not in STOPS and d < TARGET[sid]:
                if sid in UNV: F = min(TARGET[sid] / d, UMAX); y = fade(tile(y, F), 45, 110)
                else: F = min(TARGET[sid] / d, FMAX); y = fade(pstretch(y, F, "keep"), 25, 110)
        except Exception as ex: print("fail", r["file"], repr(ex)[:80]); continue
        per[r["speaker"]] += 1; k += 1; spk = r["speaker"].replace("vctk_", ""); i = f"{sid}__{spk}_{r['file'][:-4]}_{TAG}"
        sf.write(f"{C}/cand_{TAG}/{sid}/{i}.wav", pad(norm(y)), SR, subtype="PCM_16")
        fo.write(json.dumps(dict(id=i, sid=sid, tag=TAG, kind="other", speaker=spk, accent=r["accent"], utt=r["utterance"][:-4], k=0, word=r["word"], sym=r["espeak_unit"], cs=r["start"], ce=r["end"], F=round(F, 2), dur=round(len(y) / SR, 3), prior=0.0, pitch="keep", prev="", next=""), ensure_ascii=False) + "\n"); n += 1
print("cands", n, {s: len(v) for s, v in rows.items()})
