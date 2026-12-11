"""v5: evaluate the students (classifier metrics as in v4 and the verifier head).  python eval_tiny5.py RUN_DIR OUT_JSON"""
import os, sys, json, numpy as np, torch
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from data import *
from tiny5 import *
import evaluate, evalsets
from vereval import Evaluator
run, outp = sys.argv[1:3]; dev = "cuda"
packs = [Pack(os.path.join(V4, "work", n)) for n in ("so762", "cp")]
S, items, near, ph = evaluate.get_sets(packs)
class Dz(dict):
    files = property(lambda s: list(s.keys()))
res = {}
for n in ("1mb", "3mb", "5mb"):
    fp = os.path.join(run, n + ".pt")
    if not os.path.exists(fp): continue
    class Stu(torch.nn.Module):
        def __init__(self): super().__init__(); self.mel = LogMelTorch(); self.net = Tiny5(**CFG[n])
        def forward(self, x, lo=None, hi=None): return self.net(self.mel(x.float()).unsqueeze(1))
    st = Stu().to(dev); st.load_state_dict(torch.load(fp, map_location="cpu")); st.eval()
    R = evaluate.full_eval(st, packs, "tiny5_" + n); print(evaluate.brief(R), flush=True)
    @torch.no_grad()
    def feats(waves):
        E_, L_ = [], []
        for i in range(0, len(waves), 256):
            ws, lo, hi = zip(*[fit_window(x) for x in waves[i:i + 256]]); x = torch.from_numpy(np.stack(ws)).to(dev)
            e = st.net.embed(st.mel(x).unsqueeze(1)); E_.append(e.cpu()); L_.append(st.net.classify(e).cpu())
        return torch.cat(E_).numpy(), torch.cat(L_).numpy()
    Z = Dz()
    for k, v in S.items():
        if v:
            Z[f"E_{k}__F"], Z[f"E_{k}__L"] = feats([w for _, w in v]); Z[f"E_{k}__y"] = np.array([it["y"] for it, _ in v]); Z[f"E_{k}__ids"] = np.array([it["id"] for it, _ in v])
            Z[f"E_{k}__voice"] = np.array([it["voice"] for it, _ in v]); Z[f"E_{k}__method"] = np.array([it["method"] for it, _ in v]); Z[f"E_{k}__intended"] = np.array([it.get("intended", it["y"]) for it, _ in v])
    for k, (ws, ys, meta) in ph.items():
        Z[f"E_{k}__F"], Z[f"E_{k}__L"] = feats(ws); Z[f"E_{k}__y"] = ys
    ev = Evaluator(Z, near)
    @torch.no_grad()
    def fn(F_, L_, k): return torch.sigmoid(st.net.verify(torch.tensor(F_, device=dev), torch.tensor(L_, device=dev), torch.tensor(np.asarray(k), device=dev))).cpu().numpy()
    def base(F_, L_, k): return torch.softmax(torch.tensor(L_), -1).numpy()[np.arange(len(k)), np.asarray(k)]
    res[n] = {"classifier": R, "verifier": ev.evaluate(ev.score_all(fn), "tiny5 %s verifier" % n), "baseline": ev.evaluate(ev.score_all(base), "tiny5 %s classifier-prob" % n)}
    r = res[n]["verifier"]
    for mm in ("honest@10", "honest@5"): print(n, mm, {k: round(v, 3) for k, v in r[mm].items() if k in ("ac_T1", "ac_T1_no_g002", "aw_T3", "child_iso_ac", "child_iso_aw_near")}, flush=True)
json.dump(res, open(outp, "w"), indent=1, default=float)
