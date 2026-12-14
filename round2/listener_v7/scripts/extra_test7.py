"""free tests before training on the new data: (a) 40 owner-approved phoneme-collection clips (expected correct), (b) Hindi-speaker letter names of the val/test speakers (expected NOT accepted for the letter's sound).
   python -I extra_test7.py NAME onnx FILE.onnx SIZE_KEY | python -I extra_test7.py big big ../../listener_v6/export/listener_v6.pt   (CPU/GPU; threshold target 0.1 and 0.05 from export/thresholds.json)"""
import os, sys, json, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.dirname(HERE); ROOT = os.path.dirname(os.path.dirname(V7)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V7, "export"))
import soundfile as sf
name, kind, path = sys.argv[1:4]; SIDS = json.load(open(os.path.join(V7, "export", "sids.json"))); TH = json.load(open(os.path.join(V7, "export", "thresholds.json")))
pc = [json.loads(l) for l in open(os.path.join(V7, "work", "registry7_extra.jsonl"))]; ln = [json.loads(l) for l in open(os.path.join(V7, "work", "neg7_extra.jsonl"))]
rd = lambda p: sf.read(os.path.join(ROOT, p), dtype="float32")[0]
if kind == "onnx":
    from scorer import TinyListener; L = TinyListener(path, size_key=sys.argv[4], target="0.1"); key = "tiny_" + sys.argv[4]
    def judge(w, s, tgt): L.target = tgt; L.cfg = L.T["x"][tgt]; r = L.judge(w, s); return r["verdict"], r["top3"][0]
else:
    import torch; sys.path.insert(0, os.path.join(os.path.dirname(V7), "listener_v6", "export")); sys.path.remove(os.path.join(V7, "export")); from scorer import load_scorer
    sc = load_scorer(path, None, "cuda"); key = "big"; T = TH["big"]; det = np.array(T["detector"]["w"])
    from listener_v4_features import trim
    import importlib.util as iu; sp = iu.spec_from_file_location('tiny_scorer', os.path.join(V7, 'export', 'scorer.py')); m = iu.module_from_spec(sp); sp.loader.exec_module(m); TinyListener = m.TinyListener
    def judge(w, s, tgt):
        cfg = T["x"][tgt]; k = SIDS.index(s)
        with torch.no_grad():
            x = torch.tensor(w)[None].cuda(); f = sc.features(x); lg = sc.head(f); kk = torch.tensor([k]).cuda(); q = torch.softmax(lg, -1)[0].cpu().numpy()
            p = float(torch.stack([torch.sigmoid(v(f, lg, kk, sc.mu, sc.sd)) for v in sc.vms]).mean())
        c = "phone" if 1 / (1 + np.exp(-TinyListener._cond_features(trim(w)) @ det)) > 0.5 else "clean"; t = cfg["per_sound"][c].get(s, cfg["global_by_condition"][c])
        return ("correct" if p >= t else ("wrong" if p < T["t_lo_10pct_of_correct_below"] else "not_sure")), SIDS[int(q[:47].argmax())]
out = {}
for tgt in ("0.1", "0.05"):
    a = {"correct": 0, "not_sure": 0, "wrong": 0}; top1 = 0; miss = []
    for r in pc:
        v, t = judge(rd(r["path"]), r["sid"], tgt); a[v] += 1; top1 += t == r["sid"]; 
        if v != "correct": miss.append(r["id"] + ":" + v + "/" + t)
    b = {"correct": 0, "not_sure": 0, "wrong": 0}; nb = collections = 0
    for r in ln:
        if r["split"] == "train": continue
        v, _ = judge(rd(r["path"]), r["intended"], tgt); b[v] += 1; nb += 1
    out[tgt] = dict(pcoll_n=len(pc), pcoll=a, pcoll_top1=top1, pcoll_not_correct=miss, ln_valtest_n=nb, ln=b)
    print(name, tgt, json.dumps(out[tgt]))
json.dump(out, open(os.path.join(V7, "preds", f"extra_{name}.json"), "w"), indent=1)
