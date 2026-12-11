"""Convert the 88 real clips (refdata/manifest.jsonl) into target voices (vcreview/voices/<spk>/ref.wav) on spark.
Uses the owner's Seed-VC code and checkpoints READ-ONLY (code copied to vcreview/seedvc/, checkpoints symlinked), run with the
sound-garden-voice venv python (no changes to it). Output: vcreview/trial/<mode>/<spk>/<clipname>.wav + trial/manifest_<mode>.jsonl.

  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ~/kamal/sound-garden-voice/venv/bin/python scripts/conv_trial.py f0|plain|cbvc [voice ...]
Settings equal the owner's run (run_vc.py): 30 diffusion steps, auto_f0_adjust, seed 1, 0.15 s silence pad on the input.
Output is cut to the sound (40 dB below the peak, 30 ms margin) and saved as 22.05 kHz mono 16-bit wav.
"""
import sys, os, json, time, traceback
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H = os.path.abspath(os.path.join(V, ".."))
mode = sys.argv[1]
voices = sys.argv[2:] or sorted(os.listdir(os.path.join(V, "voices")))
voices = [v for v in voices if os.path.isdir(os.path.join(V, "voices", v))]
sys.path.insert(0, os.path.join(V, "seedvc")); os.chdir(os.path.join(V, "seedvc"))
import numpy as np, soundfile as sf, librosa, torch
import perth
class _NoMark:
    def apply_watermark(self, wav, sample_rate=None, **k): return wav
perth.PerthImplicitWatermarker = _NoMark  # native watermark lib missing on spark; research clips only
meta = json.load(open(os.path.join(V, "voices", "voices.json")))
rows = [json.loads(l) for l in open(os.path.join(H, "refdata", "manifest.jsonl"))]
rows = [r for r in rows if r["status"] == "real"]
print(len(rows), "source clips", voices, mode, flush=True)


def last(gen):
    full = None
    try:
        for _, full in gen: pass
    except StopIteration as e: full = e.value
    if isinstance(full, tuple): full = full[-1]
    return full


if mode in ("f0", "plain"):
    from seed_vc_wrapper import SeedVCWrapper
    vc = SeedVCWrapper()
    def conv(src, ref):
        y = last(vc.convert_voice(src, ref, diffusion_steps=30, f0_condition=(mode == "f0"), auto_f0_adjust=True, stream_output=True))
        return np.asarray(y).squeeze(), (44100 if mode == "f0" else 22050)
else:
    from chatterbox.vc import ChatterboxVC
    cb = ChatterboxVC.from_pretrained("cuda")
    def conv(src, ref):
        y = cb.generate(src, target_voice_path=ref)
        return y.squeeze().cpu().numpy(), cb.sr

tmp = os.path.join(V, "work", "srcpad"); os.makedirs(tmp, exist_ok=True)
out_rows = []
mpath = os.path.join(V, "trial", f"manifest_{mode}.jsonl")
os.makedirs(os.path.join(V, "trial"), exist_ok=True)
done = {}
if os.path.exists(mpath):
    for l in open(mpath):
        r = json.loads(l); done[r["path"]] = r
t0 = time.time()
for spk in voices:
    od = os.path.join(V, "trial", mode, spk); os.makedirs(od, exist_ok=True)
    ref = os.path.join(V, "voices", spk, "ref.wav")
    for r in rows:
        name = os.path.splitext(r["path"].replace("clips/", "").replace("/", "_"))[0]
        rel = os.path.join("trial", mode, spk, name + ".wav")
        if rel in done:
            out_rows.append(done[rel]); continue
        sp = os.path.join(tmp, name + ".wav")
        if not os.path.exists(sp):
            y, sr = librosa.load(os.path.join(H, "refdata", r["path"]), sr=44100, mono=True)
            pad = np.zeros(int(0.15 * sr), dtype=np.float32)
            sf.write(sp, np.concatenate([pad, y, pad]), sr)
        try:
            torch.manual_seed(1)
            y, sr = conv(sp, ref)
            y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=22050) if sr != 22050 else y.astype(np.float32)
            env = librosa.feature.rms(y=y, frame_length=441, hop_length=110)[0]
            db = 20 * np.log10(env + 1e-9)
            act = np.where(db > db.max() - 40)[0]
            a, b = max(0, act[0] * 110 - 660), min(len(y), act[-1] * 110 + 441 + 660)
            y = y[a:b]
            sf.write(os.path.join(V, rel), y, 22050, subtype="PCM_16")
        except Exception:
            print("FAIL", spk, name, traceback.format_exc()[-300:], flush=True); continue
        nr = {"path": rel, "sid": r["sid"], "ipa": r["ipa"], "spk": "vc_" + spk, "accent": meta[spk]["accent_recalled"], "gender": meta[spk]["gender"],
              "source": f"vc_{mode}", "duration": round(len(y) / 22050, 3), "tier": "research", "status": "converted",
              "src_clip": r["path"], "src_spk": r["spk"], "src_source": r["source"], "model": {"f0": "Seed-VC f0 44k", "plain": "Seed-VC 22k", "cbvc": "Chatterbox VC"}[mode],
              "target_corpus": "VCTK CC BY 4.0", "note": "derived from the reference course: internal only" if r["source"] == "readingcraft" else "derived from the human teacher take"}
        out_rows.append(nr)
        if len(out_rows) % 40 == 0:
            print(spk, len(out_rows), f"{time.time()-t0:.0f}s", flush=True)
            with open(mpath, "w") as f:
                for x in out_rows: f.write(json.dumps(x) + "\n")
with open(mpath, "w") as f:
    for x in out_rows: f.write(json.dumps(x) + "\n")
print("DONE", len(out_rows), f"{time.time()-t0:.0f}s", flush=True)
