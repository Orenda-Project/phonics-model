"""Blind pairs for the judge. usage: bake3_blind.py NEWDIR OUTNAME [CURDIR]  -> res/bake3/judge/OUTNAME/<sid>/{X,Y}.wav (random order per sound) and prints the key as JSON (the caller keeps it; it is NOT stored next to the pairs).
Sounds whose NEW wav is byte-identical to CURRENT are still written (the judge must say tie)."""
import sys, os, json, random, shutil
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); B3 = f"{S}/res/bake3"
new, name = sys.argv[1:3]; cur = sys.argv[3] if len(sys.argv) > 3 else f"{S}/res/bake/Yg9_250fix_p228/best_clean"
new = new if new.startswith("/") else f"{B3}/{new}"; rnd = random.Random(); key = {}
out = f"{B3}/judge/{name}"; shutil.rmtree(out, ignore_errors=True)
for f in sorted(os.listdir(new)):
    if not f.endswith(".wav"): continue
    sid = f[:-4]; flip = rnd.random() < 0.5; os.makedirs(f"{out}/{sid}")
    shutil.copy(f"{new}/{f}", f"{out}/{sid}/{'X' if flip else 'Y'}.wav"); shutil.copy(f"{cur}/{f}", f"{out}/{sid}/{'Y' if flip else 'X'}.wav"); key[sid] = {"X": "new" if flip else "current", "Y": "current" if flip else "new"}
print(json.dumps(key))
