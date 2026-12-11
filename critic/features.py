"""Features for the critic: frozen speech-encoder embeddings (mean+std pooled, every layer) + gates.py measurements.
Nothing here decides anything; it only turns a clip into numbers."""
import os, hashlib, csv
import numpy as np
from _paths import INV_TSV

SR16 = 16000
ENCODERS = {"wavlm": "microsoft/wavlm-base-plus", "wav2vec2": "facebook/wav2vec2-base"}


def all_sids():
    return [r["sid"] for r in csv.DictReader(open(INV_TSV, encoding="utf-8"), delimiter="\t")]


def load16(path):
    """mono 16 kHz float32, peak-normalised, silence trimmed (-40 dB from peak, 30 ms margin), padded to >= 0.3 s."""
    import soundfile as sf, librosa
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR16:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR16)
    return prep(y)


def prep(y):
    pk = np.abs(y).max() + 1e-9
    y = (y / pk * 0.9).astype(np.float32)
    hop = 160
    n = len(y) // hop
    if n > 2:
        e = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
        idx = np.where(e > e.max() - 40)[0]
        a, b = max(0, idx[0] * hop - 480), min(len(y), (idx[-1] + 1) * hop + 480)
        y = y[a:b]
    if len(y) < int(0.3 * SR16):
        y = np.pad(y, (0, int(0.3 * SR16) - len(y)))
    return y


def augment(y, rng):
    """Light augmentation for tiny training sets: pitch +-2.5 semitones, speed 0.9-1.1, noise 25-40 dB SNR, gain."""
    import librosa
    y = librosa.effects.pitch_shift(y, sr=SR16, n_steps=float(rng.uniform(-2.5, 2.5)))
    r = float(rng.uniform(0.9, 1.1))
    y = librosa.effects.time_stretch(y, rate=r)
    snr = rng.uniform(25, 40)
    y = y + rng.standard_normal(len(y)).astype(np.float32) * (np.sqrt((y ** 2).mean()) / 10 ** (snr / 20))
    return prep(y.astype(np.float32))


class Embedder:
    def __init__(self, name, device=None):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.name = name
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = AutoModel.from_pretrained(ENCODERS[name]).to(self.dev).eval()

    def __call__(self, y16):
        """-> float32 array [n_layers+1, 2*D]: per-layer mean and std over time."""
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(y16)[None].to(self.dev)
            x = (x - x.mean()) / (x.std() + 1e-7)  # both encoders were trained with normalised input
            hs = self.m(x, output_hidden_states=True).hidden_states
            h = t.stack([h[0] for h in hs])  # [L+1, T, D]
            out = t.cat([h.mean(1), h.std(1)], dim=-1)
        return out.float().cpu().numpy()


def clip_key(path, enc, aug):
    st = os.stat(path)
    return hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{enc}|{aug}".encode()).hexdigest()


def embed_items(items, enc, cache_dir, augment_n=0, seed=0, embedder=None, aug_mask=None):
    """items: list of dicts with 'path'. Returns (E [N, L+1, 2D], idx list of (item_index, aug_id)). aug_id 0 = clean."""
    os.makedirs(cache_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    embs, idx = [], []
    for i, it in enumerate(items):
        wav = None
        for a in range((augment_n if (aug_mask is None or aug_mask[i]) else 0) + 1):
            cp = os.path.join(cache_dir, clip_key(it["path"], enc, a) + ".npy")
            if os.path.exists(cp):
                e = np.load(cp)
            else:
                if embedder is None:
                    embedder = Embedder(enc)
                if wav is None:
                    wav = load16(it["path"])
                e = embedder(wav if a == 0 else augment(wav, np.random.default_rng(seed * 100003 + i * 101 + a)))
                np.save(cp, e.astype(np.float32))
            embs.append(e)
            idx.append((i, a))
    return np.stack(embs), idx


GATE_NAMES = ["dur", "total", "rms_db", "peak_db", "voiced_frac", "hnr", "tail_voiced", "centroid_khz", "flatness", "lowband_ratio", "zcr"]


def gate_features(path):
    """gates.py measurements (+ a few spectral ones) as a vector. NaN -> 0."""
    import gates, librosa
    y = gates.load(path)
    try:
        m = gates.measure(y)
        v = [m["dur"], m["total"], m["rms_db"], 20 * np.log10(m["peak"] + 1e-9), m["voiced_frac"],
             0.0 if np.isnan(m["hnr"]) else m["hnr"], m["tail_voiced"]]
        seg = m["seg"]
    except Exception:
        v = [len(y) / gates.SR, len(y) / gates.SR, -40, 0, 0, 0, 0]
        seg = y
    seg = np.pad(seg, (0, max(0, 1024 - len(seg))))
    S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=256, center=False)) ** 2
    f = np.linspace(0, gates.SR / 2, S.shape[0])
    P = S.sum(1) + 1e-12
    v += [float((f * P).sum() / P.sum() / 1000), float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean()),
          float(P[f < 1000].sum() / P.sum()), float(librosa.feature.zero_crossing_rate(seg).mean())]
    return np.nan_to_num(np.array(v, dtype=np.float32))


def gate_items(items, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    out = []
    for it in items:
        cp = os.path.join(cache_dir, clip_key(it["path"], "gates", 0) + ".npy")
        if os.path.exists(cp):
            out.append(np.load(cp))
        else:
            g = gate_features(it["path"])
            np.save(cp, g)
            out.append(g)
    return np.stack(out)
