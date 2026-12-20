"""Cross-check with the bake3 selection critics (wav2vec2-lv-60-espeak phones + teacher_tf5), a view the bake4 selector never used. usage: bake4_cross.py OUT.json DIR_NEW [DIR_BAKE3] -> per sound: phones, vowel heard, target heard, t5, t5 top-1 for NEW and BAKE3 takes."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *
import soundfile as sf
out_fn, new = sys.argv[1:3]; b3 = sys.argv[3] if len(sys.argv) > 3 else f"{S}/res/bake3/final_p228/best_clean"
cr = Crit3(); res = {}
for f in sorted(os.listdir(new)):
    if not f.endswith(".wav"): continue
    sid = f[:-4]; d = {}
    for tag, dd in (("new", new), ("bake3", b3)):
        y, sr = sf.read(f"{dd}/{f}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        ph = cr.phones(y); ver, top1, _ = cr.tf5(y, sid); d[tag] = {"phones": ph, "vowel": has_vowel(ph), "target": target_heard(sid, ph), "t5": round(ver, 3), "t5top1": top1}
    res[sid] = d; print(sid.ljust(18), "NEW", d["new"], "| BAKE3", d["bake3"], flush=True)
json.dump(res, open(out_fn, "w"), indent=1)
