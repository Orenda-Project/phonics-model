"""Crosstest step 2 (spark, GPU): score every clip with
  v4  = listener v4 round-3 xlsr classifier via round2/listener_v4/scorer.py (export/listener_v4.pt)   [main listener]
  D   = v5 arm D classifier (clean validation fold)  and  ver = v5 verifier trained on its embeddings (v5/ver_D.pt)
Same preprocessing for every clip (data.prep: peak 0.9, trim -40 dB, 16 kHz). Real reference = T1 (102 held-out real clips of 3 website speakers; never trained on).
  python -I score_all.py  -> crosstest/scores.jsonl  (one line per clip) and crosstest/thresholds.json"""
import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = os.path.expanduser("~/kamal/phonics-model"); CT = f"{R}/round2/crosstest"; V4 = f"{R}/round2/listener_v4"
sys.path.insert(0, V4); sys.path.insert(0, f"{V4}/scripts"); sys.dont_write_bytecode = True
from v4lib import SIDS
from data import prep, load16, fit_window
import evalsets
from scorer import load_scorer
from model import Listener
dev = "cuda"
# r4 copy of crosstest/scripts/score_all.py: same listener, same preprocessing, same thresholds; only the input list and output file are arguments.
CLIPS, OUT = sys.argv[1], sys.argv[2]
m4 = load_scorer(f"{V4}/export/listener_v4.pt", None, dev); assert m4.sids == SIDS
T4 = {"10": float(m4.t_honest[0.10]), "5": float(m4.t_honest[0.05])}
D = Listener("xlsr", pretrained=False, mask_p=0.0).to(dev); D.load_state_dict(torch.load(f"{V4}/v5/runs/armD_voices_clean/final.pt", map_location="cpu")); D.eval()
vj = json.load(open(f"{V4}/v5/ver_D.json")); TD = {"10": vj["baseline_v4_classifier"]["thr"]["0.1"], "5": vj["baseline_v4_classifier"]["thr"]["0.05"]}; TV = {"10": vj["verifier"]["thr"]["0.1"], "5": vj["verifier"]["thr"]["0.05"]}
ck = torch.load(f"{V4}/v5/ver_D.pt", map_location="cpu")
class Verif(nn.Module):   # copy of scripts/verifier.py (that file trains on import, so it cannot be imported)
    def __init__(s, mu, sd, D=2048):
        super().__init__(); s.mu, s.sd = mu, sd; s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 384), nn.GELU()); s.emb = nn.Embedding(47, 64)
        s.net = nn.Sequential(nn.Linear(384 + 64 + 5, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, f, lg, k):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        ex = torch.cat([lpk, mx, lpk - mx, lp[:, 47:48], (lp[:, :47] > lpk).float().sum(1, keepdim=True) / 47], 1)
        return s.net(torch.cat([s.f((f - s.mu.to(f.device)) / s.sd.to(f.device)), s.emb(k), ex], 1)).squeeze(1)
vers = []
for st in ck["states"]:
    v = Verif(ck["mu"], ck["sd"]).to(dev); v.load_state_dict(st); vers.append(v.eval())
pass

items = [r for r in evalsets.read_meta()[0].values() if r["role"] == "T1"]
clips = [{"row": "real_T1", "sid": SIDS[r["y"]], "voice": r["voice"], "path": r["path"], "id": r["id"]} for r in items]
if "--noreal" in sys.argv: clips = []
for l in open(CLIPS):
    r = json.loads(l); clips.append({"row": r["row"], "sid": r["sid"], "voice": r["row"], "path": r["path"], "id": r["row"] + "/" + r["sid"] + "/" + os.path.basename(r["path"])})
print("clips", len(clips), flush=True)
out = open(OUT, "w")
with torch.no_grad():
    for i, c in enumerate(clips):
        w = prep(load16(c["path"])); k = SIDS.index(c["sid"])
        p = m4(torch.tensor(w)[None].to(dev)).exp()[0].cpu().numpy()
        x, lo, hi = fit_window(w); x = torch.from_numpy(x)[None].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = D(x, torch.tensor([lo], device=dev), torch.tensor([hi], device=dev), return_feat=True)
        lg, f = lg.float().half().float(), f.float().half().float()   # same fp16 rounding as the stored features
        pd = torch.softmax(lg, -1)[0].cpu().numpy(); pv = float(np.mean([torch.sigmoid(v(f, lg, torch.tensor([k], device=dev))).item() for v in vers]))
        t3 = np.argsort(-p[:47])[:3]
        out.write(json.dumps({"row": c["row"], "sid": c["sid"], "voice": c["voice"], "id": c["id"], "dur_s": round(len(w) / 16000, 3),
            "v4_top3": [[SIDS[j], round(float(p[j]), 3)] for j in t3], "v4_p_intended": round(float(p[k]), 4), "v4_p_not_clean": round(float(p[47]), 4),
            "D_top1": SIDS[int(np.argmax(pd[:47]))], "D_p_intended": round(float(pd[k]), 4), "ver_p_correct": round(pv, 4)}) + "\n")
        if i % 100 == 0: print(i, flush=True)
out.close()
