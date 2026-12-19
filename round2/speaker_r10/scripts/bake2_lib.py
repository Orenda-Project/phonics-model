"""Shared bits for the wider take search (res/bake2). Deterministic synth of one isolated sound from a fixnoise ONNX, phone critic (wav2vec2 espeak CTC),
teacher listener v6 (big). Run with ~/kamal/sound-garden-listen/venv/bin/python -I (has onnxruntime + torch). Nothing here writes outside res/bake2."""
import os, sys, json, csv, zlib
import numpy as np
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"
os.environ["HF_HOME"] = R + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ")
EXP = {"cons-m": "m", "cons-n": "n", "digraph-ng": "ŋ", "cons-l": "l", "cons-r": "ɹ r", "cons-f": "f", "cons-s": "s", "digraph-sh": "ʃ", "digraph-th-quiet": "θ",
       "cons-v": "v", "cons-z": "z", "digraph-zh": "ʒ", "digraph-th-voiced": "ð", "cons-y": "j", "cons-w": "w", "cons-h": "h", "extra-qu": "k kw",
       "stop-p": "p", "stop-b": "b", "stop-t": "t", "stop-d": "d", "stop-ck": "k", "stop-g": "ɡ g", "stop-j": "dʒ ʒ", "digraph-ch": "tʃ ʃ"}
HOLD = list(EXP)[:17]          # the 17 held / glide consonants of vowtest10
STOPS = list(EXP)[17:]
VOW_EQ = {"short-a": "æ a ɑ", "short-e": "ɛ e", "short-i": "ɪ i", "short-o": "ɒ ɑ ɔ", "short-u": "ʌ ɐ ə", "short-oo": "ʊ u", "long-a": "eɪ e ɪ", "long-e": "iː i ɪ",
          "long-i": "aɪ a ɪ", "long-o": "əʊ oʊ ə ʊ o", "long-oo": "uː u ʊ", "aw-au": "ɔː ɔ ɒ", "oi-oy": "ɔɪ ɔ ɪ", "ow-ou": "aʊ a ʊ", "r-ar": "ɑː ɑ a", "r-or": "ɔː ɔ",
          "r-er": "ɜː ɜ ɐ ə", "r-ear": "ɪə ɪ i ə", "r-air": "eə e ɛ ə", "schwa": "ə ɐ ʌ", "r-ure": "ʊə ʊ u ə"}
def has_vowel(ph): return any(c in V for c in ph)
def target_heard(sid, ph):
    toks = ph.split()
    if sid in EXP: return any(t in toks for t in EXP[sid].split())
    ex = VOW_EQ.get(sid, "").split()
    return any(t in toks or any(c in t for c in e if c != "ː") for t in toks for e in ex)
STOPSET = set(STOPS)
GRID_T_STOP = [0.08, 0.12, 0.18, 0.25]; GRID_T = [0.35, 0.5, 0.7, 0.9, 1.2]
def load_sounds():
    ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); return ids
class Synth:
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
    def ls_for(self, sid, T):   # same recipe as bake10: length_scale from the nw=0 duration at ns 0.3
        if sid not in self.d0: self.d0[sid] = max(self.dur(self.syn(sid, 0.3, 1.0, 0.0, 0)), 0.05)
        return float(np.clip(T / self.d0[sid], 0.2, 8.0))
    def render(self, sid, T, ns, nw, seed):
        y = self.syn(sid, ns, self.ls_for(sid, T), nw, seed); return y / (np.abs(y).max() + 1e-9) * 0.9
class Critics:
    def __init__(self, dev=os.environ.get("CRIT_DEV", "cuda"), threads=2):
        import torch, huggingface_hub, librosa
        from transformers import AutoModelForCTC
        torch.set_num_threads(threads); self.torch = torch; self.librosa = librosa; self.dev = dev if torch.cuda.is_available() else "cpu"
        M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
        vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); self.inv = {v: k for k, v in vocab.items()}
        self.pm = AutoModelForCTC.from_pretrained(M).eval().to(self.dev)
        EX = f"{R}/round2/listener_v6/export"; sys.path.insert(0, EX); sys.dont_write_bytecode = True
        from scorer import load_scorer
        self.v6 = load_scorer(f"{EX}/listener_v6.pt", None, self.dev); self.sids = self.v6.sids
    def r16(self, y22):
        return self.librosa.resample(y22, orig_sr=22050, target_sr=16000)
    def logits(self, y22):
        y = self.r16(y22); y = np.concatenate([np.zeros(3200, "float32"), y, np.zeros(3200, "float32")]); y = (y - y.mean()) / (y.std() + 1e-7)
        with self.torch.no_grad(): return self.pm(self.torch.from_numpy(y)[None].to(self.dev)).logits[0].float().cpu().numpy()
    def decode(self, lg):
        out, prev = [], None
        for i in lg.argmax(-1).tolist():
            if i != prev and self.inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): out.append(self.inv[i])
            prev = i
        return " ".join(out)
    def phones(self, y22): return self.decode(self.logits(y22))
    def v6ver(self, y22, sid):
        y = self.r16(y22); y = y / (np.abs(y).max() + 1e-9) * 0.9; _, ix = self.librosa.effects.trim(y, top_db=40); mg = int(0.05 * 16000); y = y[max(0, ix[0] - mg):ix[1] + mg]
        w = self.torch.tensor(y)[None].to(self.dev); k = self.torch.tensor([self.sids.index(sid)], device=self.dev)
        with self.torch.no_grad():
            lp = self.v6(w).exp()[0].cpu().numpy(); ver = float(self.v6.verify(w, k)[0])
        return ver, self.sids[int(np.argmax(lp[:47]))]
