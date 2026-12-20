"""Gauntlet C (res/bake3). Selection critic = teacher_tf5 p(correct for the target sound) + wav2vec2-espeak phone recogniser (target heard, no vowel after it).
Nothing here is used by the judge (judge = WavLM similarity to human bar clips + tailvowel10, see bake3_judge.py). Run with ~/kamal/sound-garden-listen/venv/bin/python -I.
Outputs only under res/bake3/."""
import os, sys, json, zlib, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake2_lib import *      # R, S, EXP, HOLD, STOPSET, has_vowel, target_heard, Synth, GRID_T, GRID_T_STOP
B3 = f"{S}/res/bake3"
TF5 = f"{R}/round2/listener_v9/runs/tf5/teacher_tf5.pt"
class Crit3:
    def __init__(self, dev="cuda", threads=2):
        import torch, huggingface_hub, librosa
        from transformers import AutoModelForCTC
        torch.set_num_threads(threads); self.torch = torch; self.librosa = librosa; self.dev = dev if torch.cuda.is_available() else "cpu"
        M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
        vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); self.inv = {v: k for k, v in vocab.items()}
        self.pm = AutoModelForCTC.from_pretrained(M).eval().to(self.dev)
        EX = f"{R}/round2/listener_v6/export"; sys.path.insert(0, EX); sys.dont_write_bytecode = True
        from scorer import load_scorer
        self.t5 = load_scorer(TF5, None, self.dev); self.sids = self.t5.sids
    def r16(self, y22): return self.librosa.resample(y22, orig_sr=22050, target_sr=16000)
    def phones(self, y22):
        y = self.r16(y22); y = np.concatenate([np.zeros(3200, "float32"), y, np.zeros(3200, "float32")]); y = (y - y.mean()) / (y.std() + 1e-7)
        with self.torch.no_grad(): lg = self.pm(self.torch.from_numpy(y)[None].to(self.dev)).logits[0].float().cpu().numpy()
        out, prev = [], None
        for i in lg.argmax(-1).tolist():
            if i != prev and self.inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): out.append(self.inv[i])
            prev = i
        return " ".join(out)
    def tf5(self, y22, sid):   # same pre-processing as bake2 v6ver
        y = self.r16(y22); y = y / (np.abs(y).max() + 1e-9) * 0.9; _, ix = self.librosa.effects.trim(y, top_db=40); mg = int(0.05 * 16000); y = y[max(0, ix[0] - mg):ix[1] + mg]
        w = self.torch.tensor(y)[None].to(self.dev); k = self.torch.tensor([self.sids.index(sid)], device=self.dev)
        with self.torch.no_grad():
            lp = self.t5(w).exp()[0].cpu().numpy(); ver = float(self.t5.verify(w, k)[0])
        return ver, self.sids[int(np.argmax(lp[:47]))], float(lp[self.sids.index(sid)])
