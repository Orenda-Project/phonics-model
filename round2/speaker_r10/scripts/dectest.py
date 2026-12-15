import sys, os, json, glob, torch, soundfile as sf, numpy as np, librosa
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/ext/piper1-gpl/src"))
from piper_tts.train.checkpoint import load_vits_model
from piper_tts.train.vits.mel_processing import spectrogram_torch
ck, out = sys.argv[1], sys.argv[2]; sid = int(sys.argv[3]); os.makedirs(out, exist_ok=True)
torch.set_num_threads(2); m = load_vits_model(ck).eval(); mg = m.model_g
fn = [n for n in dir(mg) if n.startswith("recon") or "vocoder" in n.lower()]; print("fns", fn)
for p in sorted(glob.glob(os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10/res/crit/r9_ref/*.wav"))):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    y = y / (np.abs(y).max() + 1e-9) * 0.9; yt = torch.tensor(y)[None]
    with torch.no_grad():
        spec = spectrogram_torch(yt, 1024, 22050, 256, 1024)
        o, _ = mg.infer_vocoder(spec, torch.LongTensor([spec.shape[2]]), torch.LongTensor([sid])) if 0 else mg.reconstruct(spec, torch.LongTensor([spec.shape[2]]), torch.LongTensor([sid]))
    sf.write(f"{out}/{os.path.basename(p)}", o.squeeze().numpy(), 22050)
