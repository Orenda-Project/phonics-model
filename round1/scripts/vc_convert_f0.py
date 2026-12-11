"""Seed-VC f0 44k conversion of the voiced-fricative training clips (v z zh voiced-th) to the Alice reference.
(Earlier plain version of this file: all other sounds used f0_condition=False, output 22050.)
Original: Seed-VC plain (no f0) conversion of every training clip to the Alice reference voice.
Run on spark: ~/kamal/sound-garden-voice/venv/bin/python vc_convert.py  (that venv is only used, not changed)
Pad 0.15 s silence each side (as the owner's run_vc.py), convert, then crop to the source length."""
import sys, os, json, traceback, numpy as np, soundfile as sf, librosa, torch
R = os.path.expanduser("~/kamal/phonics-model/round1")
sys.path.insert(0, f"{R}/seedvc"); os.chdir(f"{R}/seedvc")
os.environ["HF_HUB_OFFLINE"] = "1"
from seed_vc_wrapper import SeedVCWrapper
REF = f"{R}/data/alice_ref.wav"; OUT = f"{R}/data/vc_raw_f0"; os.makedirs(OUT, exist_ok=True)
VOICED = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}  # plain Seed-VC kills their buzz (vcreview); use f0 44k variant
rows = [x for x in map(json.loads, open(f"{R}/data/train_src.jsonl")) if x["sid"] in VOICED]
if len(sys.argv) > 1: rows = rows[:int(sys.argv[1])]
def last(gen):
    full = None
    try:
        for _, full in gen: pass
    except StopIteration as e: full = e.value
    if isinstance(full, tuple): full = full[-1]
    return full
vc = SeedVCWrapper(); n = 0
for x in rows:
    o = f"{OUT}/{x['id']}.wav"
    if os.path.exists(o): continue
    try:
        y, sr = librosa.load(x["path"], sr=44100, mono=True); pad = np.zeros(int(0.15 * sr))
        tmp = f"{R}/data/_tmp_in.wav"; sf.write(tmp, np.concatenate([pad, y, pad]), sr)
        torch.manual_seed(1)
        z = np.asarray(last(vc.convert_voice(tmp, REF, diffusion_steps=30, f0_condition=True, auto_f0_adjust=True, stream_output=True))).squeeze()
        sf.write(o, z, 44100); n += 1
        if n % 20 == 0: print("done", n, flush=True)
    except Exception: print("FAIL", x["id"], traceback.format_exc()[-300:], flush=True)
print("DONE", n)
