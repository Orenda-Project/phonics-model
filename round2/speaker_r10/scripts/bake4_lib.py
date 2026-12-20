"""Gauntlet E (res/bake4). Held-out judge measures = two phoneme recognisers the bake3 selector never used
(facebook/wav2vec2-xlsr-53-espeak-cv-ft, vitouphy/wav2vec2-xls-r-300m-timit-phoneme; the selector used wav2vec2-lv-60-espeak-cv-ft + teacher_tf5)
plus a tail-vowel measure from their CTC posteriors. Run with ~/kamal/sound-garden-listen/venv/bin/python -I. Writes only under res/bake4/."""
import os, sys, json, glob, zlib
import numpy as np
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"; B4 = f"{S}/res/bake4"
os.environ["HF_HOME"] = B4 + "/hf"; os.environ["HF_HUB_OFFLINE"] = "1"
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ")
EXP = {"cons-m": "m", "cons-n": "n", "digraph-ng": "ŋ", "cons-l": "l", "cons-r": "ɹ r", "cons-f": "f", "cons-s": "s", "digraph-sh": "ʃ", "digraph-th-quiet": "θ",
       "cons-v": "v", "cons-z": "z", "digraph-zh": "ʒ", "digraph-th-voiced": "ð", "cons-y": "j", "cons-w": "w", "cons-h": "h", "extra-qu": "k kw",
       "stop-p": "p", "stop-b": "b", "stop-t": "t", "stop-d": "d", "stop-ck": "k", "stop-g": "ɡ g", "stop-j": "dʒ ʤ", "digraph-ch": "tʃ ʧ"}
CONS = list(EXP)
WEAK = ["digraph-ng", "digraph-zh", "cons-w", "digraph-th-quiet", "cons-s", "digraph-th-voiced", "stop-p", "stop-g"]
MODELS = {"xlsr": "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "timit": "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"}
SKIP = {"<pad>", "<s>", "</s>", "<unk>", "[PAD]", "[UNK]", "|", " ", ""}
class Judge:
    def __init__(self, names=("xlsr", "timit"), dev="cuda", threads=2):
        import torch, huggingface_hub, librosa
        from transformers import AutoModelForCTC
        torch.set_num_threads(threads); self.torch = torch; self.librosa = librosa; self.dev = dev if torch.cuda.is_available() else "cpu"
        self.m, self.inv, self.tok, self.vtok = {}, {}, {}, {}
        for n in names:
            M = MODELS[n]; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); self.inv[n] = {v: k for k, v in vocab.items()}
            self.m[n] = AutoModelForCTC.from_pretrained(M).eval().to(self.dev)
            self.tok[n] = {s: [vocab[t] for t in e.split() if t in vocab] for s, e in EXP.items()}
            self.vtok[n] = [i for i, s in self.inv[n].items() if s not in SKIP and any(c in V for c in s)]
    def r16(self, y22, sr=22050):
        return y22 if sr == 16000 else self.librosa.resample(y22, orig_sr=sr, target_sr=16000)
    def post(self, n, y22, sr=22050):
        y = self.r16(y22, sr); y = np.concatenate([np.zeros(3200, "float32"), y, np.zeros(3200, "float32")]); y = (y - y.mean()) / (y.std() + 1e-7)
        with self.torch.no_grad(): return self.torch.softmax(self.m[n](self.torch.from_numpy(y.astype("float32"))[None].to(self.dev)).logits[0].float(), -1).cpu().numpy()
    def span(self, y22, sr=22050):
        a = np.where(np.abs(y22) > 0.02 * np.abs(y22).max())[0]; y0, y1 = (a[0], a[-1] + 1) if len(a) else (0, len(y22))
        f0 = int((y0 / sr * 16000 + 3200) / 320); f1 = max(int((y1 / sr * 16000 + 3200) / 320), f0 + 2); return f0, f1
    def feats(self, y22, sr=22050):
        """per model: peak[s] = max over frames of summed posterior of sound s's tokens (all CONS); vt = max vowel mass in the last 35% of the voiced span; vm = mean vowel mass over the span."""
        y22 = y22.astype("float32"); f0, f1 = self.span(y22, sr); out = {}
        for n in self.m:
            p = self.post(n, y22, sr); pv = p[:, self.vtok[n]].sum(1); seg = pv[f0:f1 + 1]
            out[n] = {"peak": {s: float(p[:, t].sum(1).max()) if t else None for s, t in self.tok[n].items()}, "vt": float(seg[int(len(seg) * 0.65):].max()), "vm": float(seg.mean())}
        return out
def vec(J, y22, sr=22050):
    """feature vector: per model max over frames and mean over the voiced span of every token's posterior; + tail-vowel numbers per model
    vt = max vowel-token mass in the last 35% of the voiced span, vm = mean vowel mass over the span."""
    y22 = y22.astype("float32"); f0, f1 = J.span(y22, sr); out = []; tl = {}
    for n in J.m:
        p = J.post(n, y22, sr); seg = p[f0:f1 + 1]; out += [p.max(0), seg.mean(0)]
        pv = p[:, J.vtok[n]].sum(1)[f0:f1 + 1]; tl[n] = (float(pv[int(len(pv) * 0.65):].max()), float(pv.mean()))
    return np.concatenate(out).astype("float32"), {"vt_x": tl["xlsr"][0], "vm_x": tl["xlsr"][1], "vt_t": tl["timit"][0], "vm_t": tl["timit"][1], "dur": round(float(f1 - f0) * 0.02, 3)}
def load_wav(f):
    import soundfile as sf
    y, sr = sf.read(f, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; return y, sr
STOPSET = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
def load_sounds(): return json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json"))
class Synth:
    """same deterministic recipe as bake2/bake3 Synth (copied so that this module does not reset HF_HOME)."""
    def __init__(self, onnx, voice, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"], sess_options=so)
        self.spk = json.load(open(onnx + ".json"))["speaker_id_map"][voice]; self.ids = load_sounds(); self.d0 = {}
    def syn(self, sid, ns, ls, nw, seed):
        b = list(self.ids[sid]); i = b[:2] + [250, 0] + b[2:]
        r = np.random.default_rng(seed)
        f = {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32), "sid": np.array([self.spk], dtype=np.int64),
             "noise_z": r.standard_normal((1, 192, 2400)).astype(np.float32), "noise_dp": r.standard_normal((1, 2, 400)).astype(np.float32)}
        return self.sess.run(None, f)[0].squeeze().astype(np.float32)
    @staticmethod
    def dur(y):
        ix = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; return (ix[-1] - ix[0]) / 22050 if len(ix) else 0
    def ls_for(self, sid, T):
        if sid not in self.d0: self.d0[sid] = max(self.dur(self.syn(sid, 0.3, 1.0, 0.0, 0)), 0.05)
        return float(np.clip(T / self.d0[sid], 0.2, 8.0))
    def render(self, sid, T, ns, nw, seed):
        y = self.syn(sid, ns, self.ls_for(sid, T), nw, seed); return y / (np.abs(y).max() + 1e-9) * 0.9
