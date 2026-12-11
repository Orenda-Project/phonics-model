"""Seed-VC conversion, the owner's settings exactly (30 diffusion steps, auto F0 adjust, seed 1, 0.15 s pad already in work/src44).
  ~/kamal/sound-garden-voice/venv/bin/python vc_seed.py METHOD VOICES SRCLIST [LIMIT]
METHOD = seedvc (22 kHz, no f0) | seedvc_f0 (44 kHz). VOICES = v01,v02 or all. SRCLIST = text file with source names (one per line) or 'all'.
Output raw/<method>/<voice>/<name>.wav (skips existing).  Code is a copy of the owner's seed-vc-space (voices/seedvc)."""
import sys, os, json, time, traceback, numpy as np, soundfile as sf, torch
V = os.path.expanduser("~/kamal/phonics-model/round2/voices")
sys.path.insert(0, V + "/seedvc"); os.chdir(V + "/seedvc"); os.environ["HF_HUB_OFFLINE"] = "1"
from seed_vc_wrapper import SeedVCWrapper
method, voices, srcl = sys.argv[1:4]; srcl = srcl if srcl == "all" else os.path.abspath(srcl); f0 = method == "seedvc_f0"
vs = [x["voice"] for x in json.load(open(V + "/refs/voices.json"))] if voices == "all" else voices.split(",")
names = [json.loads(l)["name"] for l in open(V + "/work/sources.jsonl")] if srcl == "all" else [l.strip() for l in open(srcl) if l.strip()]
def last(gen):
    full = None
    try:
        for _, full in gen: pass
    except StopIteration as e: full = e.value
    if isinstance(full, tuple): full = full[-1]
    return full
vc = SeedVCWrapper(); n = 0; t0 = time.time()
for v in vs: os.makedirs(f"{V}/raw/{method}/{v}", exist_ok=True)
for nm in names:   # names outer, voices inner: a partial run covers every source for the voices of this process
    for v in vs:
        o = f"{V}/raw/{method}/{v}/{nm}.wav"
        if os.path.exists(o): continue
        try:
            torch.manual_seed(1)
            y = np.asarray(last(vc.convert_voice(f"{V}/work/src44/{nm}.wav", f"{V}/refs/{v}.wav", diffusion_steps=30, f0_condition=f0, auto_f0_adjust=True, stream_output=True))).squeeze()
            sf.write(o, y, 44100 if f0 else 22050); n += 1
            if n % 50 == 0: print("done", n, round((time.time() - t0) / n, 2), "s/clip", flush=True)
        except Exception: print("FAIL", v, nm, traceback.format_exc()[-300:], flush=True)
print("DONE", n, round(time.time() - t0))
