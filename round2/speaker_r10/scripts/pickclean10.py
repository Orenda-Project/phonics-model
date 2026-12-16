"""Re-pick baked consonant takes with the phone critic: keep takes where phonrec10 hears the right consonant and NO vowel, then best v6.
usage: pickclean10.py BAKE_DIR   (needs BAKE_DIR/phonrec.tsv, s6.jsonl, best.json) -> BAKE_DIR/best_clean/ (copy of best/ with clean takes swapped in) + best_clean.json"""
import json, collections, sys, os, shutil
D = sys.argv[1]
EXP = {"cons-m": "m", "cons-n": "n", "digraph-ng": "ŋ", "cons-l": "l", "cons-r": "ɹ r", "cons-f": "f", "cons-s": "s", "digraph-sh": "ʃ", "digraph-th-quiet": "θ",
       "cons-v": "v", "cons-z": "z", "digraph-zh": "ʒ", "digraph-th-voiced": "ð", "cons-y": "j", "cons-w": "w", "cons-h": "h", "extra-qu": "k kw"}
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ")
hasv = lambda p: any(c in V for c in p)
v6 = {}
for l in open(f"{D}/s6.jsonl"): x = json.loads(l); v6[x["row"]] = x["v6_ver"]
meta = {json.loads(l)["row"]: json.loads(l) for l in open(f"{D}/clips.jsonl")}
best = json.load(open(f"{D}/best.json")); by = collections.defaultdict(list)
for l in open(f"{D}/phonrec.tsv"):
    r, ph = (l.rstrip("\n").split("\t") + [""])[:2]; by[r.split("__")[0]].append((r, ph))
os.makedirs(f"{D}/best_clean", exist_ok=True)
for f in os.listdir(f"{D}/best"):
    if f.endswith(".wav"): shutil.copy(f"{D}/best/{f}", f"{D}/best_clean/{f}")
out = dict(best)
for sid, e in EXP.items():
    L = by[sid]; ex = e.split()
    clean = sorted(((v6.get(r, 0), r, p) for r, p in L if any(t in p.split() for t in ex) and not hasv(p)), reverse=True)
    nov = sum(not hasv(p) for _, p in L)
    tag = clean[0][1].split("__")[1] if clean else "-"
    print(f"{sid:18s} takes {len(L):3d} no-vowel {nov:3d} clean {len(clean):3d}  pick {tag:14s} v6 {clean[0][0] if clean else 0:.2f} | old v6 {best[sid]['v6']}")
    if clean and clean[0][0] >= 0.38:
        r = clean[0][1]; shutil.copy(meta[r]["path"], f"{D}/best_clean/{sid}.wav"); m = meta[r]
        out[sid] = {"v6": round(clean[0][0], 3), "target_dur": m["dur"], "noise_scale": m["ns"], "noise_w": 0.0, "draw": m["draw"], "seed": m.get("seed"), "length_scale": round(m["ls"], 4), "phones": clean[0][2]}
json.dump(out, open(f"{D}/best_clean.json", "w"), indent=1)
