"""Gauntlet S: blind pairs for the judge sub-agent. usage (.venv-h -I): cutout_blind.py NEWDIR OUTNAME [SEED] [CURDIR, default = live takes]; identical files are skipped
-> res/cutout/blind/OUTNAME/<sid>/{X,Y}.wav in random order; both re-saved the same way (22.05 kHz PCM16, silence trimmed to 20 ms lead / 40 ms tail).
The key is printed as JSON and is NOT stored on spark; the caller keeps it."""
import sys, os, json, random, shutil
import numpy as np, soundfile as sf
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); new, name = sys.argv[1:3]; cur = sys.argv[4] if len(sys.argv) > 4 else f"{S}/res/bake/Yg9_250fix_p228/best_clean"
rnd = random.Random(int(sys.argv[3])) if len(sys.argv) > 3 else random.Random(); key = {}; out = f"{S}/res/cutout/blind/{name}"; shutil.rmtree(out, ignore_errors=True)
def clean(f):
    y, sr = sf.read(f, dtype="float32"); assert sr == 22050; a = np.where(np.abs(y) > 0.01 * np.abs(y).max())[0]; y = y[a[0]:a[-1] + 1]
    return np.concatenate([np.zeros(441, "float32"), y, np.zeros(882, "float32")])
for f in sorted(os.listdir(new)):
    if not f.endswith(".wav") or not os.path.exists(f"{cur}/{f}") or open(f"{new}/{f}", "rb").read() == open(f"{cur}/{f}", "rb").read(): continue
    sid = f[:-4]; flip = rnd.random() < 0.5; os.makedirs(f"{out}/{sid}")
    sf.write(f"{out}/{sid}/{'X' if flip else 'Y'}.wav", clean(f"{new}/{f}"), 22050, subtype="PCM_16"); sf.write(f"{out}/{sid}/{'Y' if flip else 'X'}.wav", clean(f"{cur}/{f}"), 22050, subtype="PCM_16")
    key[sid] = {"X": "new" if flip else "cur", "Y": "cur" if flip else "new"}
print(json.dumps(key))
