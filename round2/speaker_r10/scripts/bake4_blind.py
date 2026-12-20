"""Blind pairs for the judge sub-agent. usage: bake4_blind.py NEWDIR OUTNAME [CURDIR]  -> res/bake4/blind/OUTNAME/<sid>/{X,Y}.wav (random order per sound). Prints the key as JSON; the caller keeps it, it is NOT stored next to the pairs.
CURDIR defaults to res/bake3/final_p228/best_clean (bake3 final). Sounds whose NEW wav is byte-identical to CURDIR are skipped."""
import sys, os, json, random, shutil, filecmp
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); B4 = f"{S}/res/bake4"
new, name = sys.argv[1:3]; cur = sys.argv[3] if len(sys.argv) > 3 else f"{S}/res/bake3/final_p228/best_clean"
rnd = random.Random(); key = {}; out = f"{B4}/blind/{name}"; shutil.rmtree(out, ignore_errors=True)
for f in sorted(os.listdir(new)):
    if not f.endswith(".wav") or not os.path.exists(f"{cur}/{f}") or filecmp.cmp(f"{new}/{f}", f"{cur}/{f}", shallow=False): continue
    sid = f[:-4]; flip = rnd.random() < 0.5; os.makedirs(f"{out}/{sid}")
    shutil.copy(f"{new}/{f}", f"{out}/{sid}/{'X' if flip else 'Y'}.wav"); shutil.copy(f"{cur}/{f}", f"{out}/{sid}/{'Y' if flip else 'X'}.wav"); key[sid] = {"X": "new" if flip else "bake3", "Y": "bake3" if flip else "new"}
print(json.dumps(key))
