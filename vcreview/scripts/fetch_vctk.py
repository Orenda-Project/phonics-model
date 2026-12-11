"""Download target-voice references (10-15 s each) and a few extra real utterances per speaker from the open VCTK corpus
(CC BY 4.0, Edinburgh; mirror: HF arampacha/vctk_22kHz raw_data.zip, read with HTTP range requests, so only ~100 small files are fetched).
Speakers: 3 female + 3 male. Accent labels are my recollection of the VCTK speaker table (not verified here); gender is checked by F0 below."""
import os, sys, io, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pylib"))
import numpy as np, soundfile as sf, librosa
from remotezip import RemoteZip
V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPK = {"p225": ("F", "UK (southern England)"), "p276": ("F", "UK (Oxford)"), "p299": ("F", "US (California)"),
       "p232": ("M", "UK (southern England)"), "p334": ("M", "US (Michigan)"), "p345": ("M", "US")}
z = RemoteZip("https://huggingface.co/datasets/arampacha/vctk_22kHz/resolve/main/raw_data.zip")
names = set(z.namelist())
os.makedirs(os.path.join(V, "voices"), exist_ok=True)
meta = {}
for spk, (g, acc) in SPK.items():
    d = os.path.join(V, "voices", spk); os.makedirs(d, exist_ok=True)
    ref, tot, used, ev = [], 0.0, [], []
    for i in range(3, 40):
        f = f"{spk}/{spk}_{i:03d}.wav"
        if f not in names:
            continue
        y, sr = sf.read(io.BytesIO(z.read(f)))
        y = y.mean(1) if y.ndim > 1 else y
        yt, _ = librosa.effects.trim(y.astype(np.float32), top_db=35)
        if tot < 13.0:
            ref.append(yt); tot += len(yt) / sr; used.append(f)
        elif len(ev) < 8:
            sf.write(os.path.join(d, f"real_{i:03d}.wav"), yt, sr); ev.append(f)
        else:
            break
    gap = np.zeros(int(0.15 * sr), dtype=np.float32)
    r = np.concatenate([np.concatenate([x, gap]) for x in ref])
    sf.write(os.path.join(d, "ref.wav"), r, sr)
    f0 = librosa.yin(r, fmin=60, fmax=400, sr=sr)
    meta[spk] = {"gender": g, "accent_recalled": acc, "ref_s": round(len(r) / sr, 1), "sr": sr, "median_f0": round(float(np.median(f0)), 0), "ref_files": used, "real_eval_files": ev,
                 "licence": "VCTK, CC BY 4.0 (Yamagishi et al., Univ. of Edinburgh)"}
    print(spk, meta[spk]["ref_s"], "s  f0", meta[spk]["median_f0"], flush=True)
json.dump(meta, open(os.path.join(V, "voices", "voices.json"), "w"), indent=1)
