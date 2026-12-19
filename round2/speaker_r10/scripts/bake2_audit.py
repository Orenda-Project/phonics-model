"""Score a folder of 47 takes with the SAME critics for every scenario. usage: bake2_audit.py DIR [LABEL] -> DIR/audit.json + one printed row.
Per sound: phones heard, vowel (any vowel symbol), target heard, teacher v6 (verifier prob), v6 top1. Totals: vowel heard over the 17 held/glide consonants (and over the 8 stops, reported apart),
target heard /47 (consonants by phone table, vowels by a loose equivalence), v6 mean and count >= 0.38 (the ruler's measure applied to the takes)."""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake2_lib import *
import soundfile as sf
D = sys.argv[1].rstrip("/"); cr = Critics(); res = {}
for sid in load_sounds():
    p = f"{D}/{sid}.wav"
    if not os.path.exists(p): continue
    y, sr = sf.read(p, dtype="float32"); assert sr == 22050
    ph = cr.phones(y); ver, top1 = cr.v6ver(y, sid)
    res[sid] = {"phones": ph, "vowel": has_vowel(ph), "target": target_heard(sid, ph), "v6": round(ver, 4), "top1": top1, "dur": round(Synth.dur(y), 3)}
json.dump(res, open(f"{D}/audit.json", "w"), indent=1, ensure_ascii=False)
H = [res[s] for s in HOLD if s in res]; St = [res[s] for s in STOPS if s in res]
print(f"{sys.argv[2] if len(sys.argv)>2 else D}: sounds {len(res)} | vowel heard hold17 {sum(r['vowel'] for r in H)}/17 stops {sum(r['vowel'] for r in St)}/8 | target heard {sum(r['target'] for r in res.values())}/{len(res)}"
      f" | clean hold17 (target, no vowel) {sum(r['target'] and not r['vowel'] for r in H)}/17 | v6 mean {sum(r['v6'] for r in res.values())/len(res):.3f} >=0.38 {sum(r['v6']>=.38 for r in res.values())}/{len(res)}")
