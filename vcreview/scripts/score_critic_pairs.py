"""Critic p(intended) and rank for source vs converted. Source speaker held out: human-source pairs use model_rc (course voice only), course-source pairs use model_human (teacher only, 23 sounds)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "critic"))
from score import score_items
from features import Embedder
from critic_lib import load_model
pairs = [json.loads(l) for l in open(sys.argv[1])]
out = sys.argv[2]
res = {}
for origin, mdir in (("human", "model_rc"), ("rc", "model_human")):
    model = load_model(os.path.join(HERE, "..", "critic", mdir))
    emb = Embedder(model[0]["encoder"])
    items, keys = [], []
    for p in pairs:
        if p["origin"] != origin: continue
        for kind in ("src", "conv"):
            items.append({"path": p[kind], "sid": p["sid"], "spk": "x", "source": kind}); keys.append((p["id"], kind))
    # dedupe sources
    sc = score_items(model, items, asr=False, embedder=emb)
    for (pid, kind), r in zip(keys, sc):
        res.setdefault(pid, {})[kind] = {"p": r["p_intended"], "rank": r["rank_intended"], "top1": r["top1"], "in_model": r["intended_in_model"], "critic": mdir}
json.dump(res, open(out, "w"))
print(len(res))
