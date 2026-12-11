"""Stage 2: Seed-VC plain -> Alice for the sentence set. Run with ~/kamal/sound-garden-voice/venv/bin/python (only used). Same settings as round 1."""
import sys, os, json, traceback, numpy as np, soundfile as sf, librosa, torch
R = os.path.expanduser("~/kamal/phonics-model/round1"); S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_piper/sent")
sys.path.insert(0, f"{R}/seedvc"); os.chdir(f"{R}/seedvc"); os.environ["HF_HUB_OFFLINE"] = "1"
from seed_vc_wrapper import SeedVCWrapper
REF = f"{R}/data/alice_ref.wav"; OUT = f"{S}/vc_raw"; os.makedirs(OUT, exist_ok=True)
rows = [json.loads(l) for l in open(f"{S}/sent_src.jsonl")]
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
        tmp = f"{S}/_tmp_in.wav"; sf.write(tmp, np.concatenate([pad, y, pad]), sr)
        torch.manual_seed(1)
        z = np.asarray(last(vc.convert_voice(tmp, REF, diffusion_steps=30, f0_condition=False, auto_f0_adjust=True, stream_output=True))).squeeze()
        sf.write(o, z, 22050); n += 1
    except Exception: print("FAIL", x["id"], traceback.format_exc()[-300:], flush=True)
print("DONE", n)
