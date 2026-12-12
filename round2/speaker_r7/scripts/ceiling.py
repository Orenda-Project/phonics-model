"""Round 7 job 1: copy-synthesis ceiling. Real reference clips (human teacher + ReadingCraft, same files as r6) -> mel (each vocoder's OWN mel settings and
sample rate) -> pretrained vocoder -> wave written at 22.05 kHz. A MACHINE test: scores come from the frozen listener v6 (score6.py).
 spark: ~/kamal/phonics-model/.venv-a/bin/python -I ceiling.py [vocoder ...]     writes audio/cs_<voc>_<set>/<sid>.wav + res/clips_cs_<voc>_<set>.jsonl
vocoders: vocos24 (charactr/vocos-mel-24khz, 24k, 100 mel) | bigvgan22 (nvidia v2 22k 80 mel 256x) | bigvgan_base (14M, 22k 80 mel) | hifigan_uni (jik876 UNIVERSAL_V1 mirror, 22k 80 mel fmax 8k) | gl (Griffin-Lim 64 it from our 80 mel)"""
import os, sys, json, numpy as np, soundfile as sf, torch, librosa
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H7 = f"{D2}/speaker_r7"; P = f"{H7}/pretrained"
sys.path.insert(0, f"{P}/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl"); sys.path.insert(0, f"{D2}/speaker_r4/pylib_vocos"); sys.path.insert(0, f"{H7}/scripts")
dev = "cuda"; SR = 22050


def quantise(model, mode):
    """fp16: round weights to fp16 ; q8: per-output-channel symmetric int8 round trip of every weight with dim > 1 (weight-only int8: 1 byte per weight)."""
    with torch.no_grad():
        for p in model.parameters():
            if mode == "q8" and p.dim() > 1:
                s = p.abs().amax(tuple(range(1, p.dim())), keepdim=True).clamp_min(1e-8) / 127; p.copy_((p / s).round().clamp(-127, 127) * s)
            elif mode in ("fp16", "q8"): p.copy_(p.half().float())
    return model


def bigvgan_loader(name, q=None):
    import bigvgan
    from bigvgan.meldataset import get_mel_spectrogram
    from bigvgan.env import AttrDict
    h = AttrDict(json.load(open(f"{P}/hf_nvidia__{name}/config.json"))); m = bigvgan.BigVGAN(h, use_cuda_kernel=False)
    m.load_state_dict(torch.load(f"{P}/hf_nvidia__{name}/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]); m = m.to(dev).eval(); m.remove_weight_norm(); quantise(m, q)

    def run(y):
        with torch.no_grad():
            mel = get_mel_spectrogram(torch.tensor(y)[None].to(dev), h); w = m(mel)[0, 0].cpu().numpy()
        return w, h.sampling_rate
    return run


def vocos_loader():
    from vocos import Vocos
    v = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()

    def run(y):
        y24 = librosa.resample(y, orig_sr=SR, target_sr=24000)
        with torch.no_grad(): w = v.decode(v.feature_extractor(torch.tensor(y24)[None].to(dev)))[0].cpu().numpy()
        return w, 24000
    return run


def hifigan_loader(q=None):
    from hifigan_model import load_hifigan
    from bigvgan.meldataset import mel_spectrogram
    G, h = load_hifigan(f"{P}/hf_csdc-atl__hifigan-universal_v1", dev); quantise(G, q)

    def run(y):
        with torch.no_grad():
            mel = mel_spectrogram(torch.tensor(y)[None].to(dev), h["n_fft"], h["num_mels"], h["sampling_rate"], h["hop_size"], h["win_size"], h["fmin"], h["fmax"], center=False)
            w = G(mel)[0, 0].cpu().numpy()
        return w, h["sampling_rate"]
    return run


def gl_loader():
    sys.path.insert(0, f"{D2}/speaker_tiny"); from common import MelFE, pad256
    mfe = MelFE().to(dev)

    def run(y):
        y = pad256(y)
        with torch.no_grad(): mel = mfe(torch.tensor(y)[None].to(dev))[0].exp().cpu().numpy()
        S = librosa.feature.inverse.mel_to_stft(mel, sr=SR, n_fft=1024, power=1.0, fmin=0, fmax=11025)
        return librosa.griffinlim(S, n_iter=64, hop_length=256, win_length=1024, n_fft=1024, random_state=0), SR
    return run


LOAD = {"vocos24": vocos_loader, "bigvgan22": lambda: bigvgan_loader("bigvgan_v2_22khz_80band_256x"), "bigvgan_base": lambda: bigvgan_loader("bigvgan_base_22khz_80band"),
        "hifigan_uni": hifigan_loader, "gl": gl_loader,
        "hifigan_uni_fp16": lambda: hifigan_loader("fp16"), "hifigan_uni_q8": lambda: hifigan_loader("q8"), "bigvgan_base_fp16": lambda: bigvgan_loader("bigvgan_base_22khz_80band", "fp16"), "bigvgan_base_q8": lambda: bigvgan_loader("bigvgan_base_22khz_80band", "q8"),
        "bigvgan22_fp16": lambda: bigvgan_loader("bigvgan_v2_22khz_80band_256x", "fp16"), "bigvgan22_q8": lambda: bigvgan_loader("bigvgan_v2_22khz_80band_256x", "q8")}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(LOAD)):
        run = LOAD[name]()
        for st in ("real_human", "real_rc"):
            rows = [json.loads(l) for l in open(f"{D2}/speaker_r6/res/clips_{st}.jsonl")]; out = []; d = f"{H7}/audio/cs_{name}_{st}"; os.makedirs(d, exist_ok=True)
            for r in rows:
                y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
                if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
                w, wsr = run(y)
                if wsr != SR: w = librosa.resample(w, orig_sr=wsr, target_sr=SR)
                p = f"{d}/{r['sid']}.wav"; sf.write(p, np.clip(w, -1, 1).astype(np.float32), SR); out.append({"row": f"cs_{name}_{st}", "sid": r["sid"], "path": p, "ref": r["path"]})
            with open(f"{H7}/res/clips_cs_{name}_{st}.jsonl", "w") as f: f.writelines(json.dumps(o) + "\n" for o in out)
            print(name, st, len(out), flush=True)
