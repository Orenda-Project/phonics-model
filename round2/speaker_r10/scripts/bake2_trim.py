"""Deterministic tail trim for held consonants. For every candidate take of a held sound that has a vowel heard, and is among the top-K by v6 with the target heard:
find where the added vowel starts from the phone recogniser frame posteriors (first frame after the last target frame whose argmax is a vowel token), cut there minus a margin
with a 15 ms linear fade, and re-score with the same critics (phones + v6). A trimmed variant is kept only if target heard AND no vowel AND v6 >= 0.38 AND duration >= MIN_DUR.
usage: bake2_trim.py [K=12]   -> res/bake2/trim/trimmed.jsonl (extra candidate rows with "cut" seconds; render with bake2_pick.apply_cut)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake2_lib import *
from bake2_pick import load, apply_cut
K = int(sys.argv[1]) if len(sys.argv) > 1 else 12; MIN_DUR = 0.30
TRIM = [s for s in HOLD if s not in ("cons-y", "cons-w", "extra-qu", "cons-h")] + ["cons-h"]   # continuants incl. h; glides w/y/qu left alone (the vowel IS the glide there) unless listed below
TRIM = [s for s in HOLD if s not in ("cons-y", "cons-w", "extra-qu")]
rows = [r for r in load() if r["sid"] in TRIM and r["target"] and r["vowel"]]
by = {}
for r in rows: by.setdefault(r["sid"], []).append(r)
cr = Critics(); syn = {}; OUT = f"{S}/res/bake2/trim"; os.makedirs(OUT, exist_ok=True); out = open(f"{OUT}/trimmed.jsonl", "w"); tested = kept = 0
vowtok = {i for i, t in cr.inv.items() if any(c in V for c in t)}
for sid in TRIM:
    tg = {i for i, t in cr.inv.items() if t in EXP[sid].split()}; got = 0
    for r in sorted(by.get(sid, []), key=lambda r: -r["v6"])[:K]:
        k = (r["model"], r["voice"])
        if k not in syn: syn[k] = Synth(f"{S}/exports/{r['model']}_fixnoise.onnx", r["voice"])
        y = syn[k].render(sid, r["T"], r["ns"], r["nw"], r["seed"]); act = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; end = (act[-1] + 1) / 22050
        am = cr.logits(y).argmax(-1); fr = 0.02; off = 3200 / 16000   # frame centre time = idx*20ms - 0.2 s pad
        last_t = max([i for i, a in enumerate(am) if a in tg] or [-1]); onset = None
        for i in range(last_t + 1, len(am)):
            if am[i] in vowtok: onset = i * fr - off; break
        if onset is None:  # no vowel after the target: the vowel is before / inside, tail trim cannot help
            cands = []
        else: cands = [onset - m for m in (0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.2)]
        for c in cands:
            c = min(c, end)
            if c < MIN_DUR: continue
            z = apply_cut(y, c); ph = cr.phones(z); tested += 1
            if target_heard(sid, ph) and not has_vowel(ph):
                ver, top1 = cr.v6ver(z, sid)
                if ver >= .38:
                    q = dict(r); q.update({"cut": round(c, 3), "dur": round(c, 3), "phones": ph, "vowel": False, "target": True, "v6": round(ver, 4), "top1": top1, "orig_phones": r["phones"], "orig_v6": r["v6"]})
                    out.write(json.dumps(q, ensure_ascii=False) + "\n"); out.flush(); kept += 1; got += 1; break   # longest passing cut
    print(sid, "trimmed-ok", got, "of", min(K, len(by.get(sid, []))), flush=True)
print("DONE tested", tested, "kept", kept)
