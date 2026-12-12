"""v6 metrics from a preds npz + the eval pack. thresholds from validation negatives only; accept-wrong measured on test negatives.
   python metrics6.py NAME [p|pc] -> prints one JSON line (and writes preds/NAME.metrics.json)"""
import os, sys, json, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import V6, SIDS
V7=os.path.join(os.path.dirname(V6),"listener_v7")
from evalsets import wthr, boot, NEAR_KEYS
TYPES = ["LN", "AV", "NEAR", "ART"]
def load_pack():
    items = pickle.load(open(os.path.join(V6, "evalpack6.pkl"), "rb")); [i.pop("wave") for i in items]; return items
def scores(P, items, PC=None, mode="p"):
    if mode == "pc": return np.array(PC)
    return np.array([P[k, i["accept"]].sum() for k, i in enumerate(items)])
def thresholds(s, items, xs=(0.10, 0.05), per_class=None):
    idx = [k for k, i in enumerate(items) if i["split"] == "val" and i["type"] in TYPES]
    sc = s[idx]; w = np.zeros(len(idx))
    for t in TYPES:
        m = np.array([items[k]["type"] == t for k in idx]); w[m] = 1.0 / m.sum() / len(TYPES)
    return {x: wthr(sc, w, x) for x in xs}
CLS = {}
for l in open(os.path.join(V6, "..", "..", "inventory", "en.tsv") if os.path.exists(os.path.join(V6, "..", "..", "inventory", "en.tsv")) else os.path.join(os.path.expanduser("~/kamal/phonics-model"), "inventory", "en.tsv")):
    p = l.rstrip("\n").split("\t")
    if p[0] != "sid": CLS[p[0]] = {"stop_like": "stop", "combo": "stop", "h": "continuant", "voiced_fricative": "continuant"}.get(p[3], p[3])
def class_thresholds(s, items, x, lam=0.5):
    """per sound-class threshold (class from inventory/en.tsv: stop, continuant, vowel), shrunk toward the global one: t = lam * t_class + (1 - lam) * t_global. validation negatives only."""
    g = thresholds(s, items, (x,))[x]; out = {}
    for c in sorted(set(CLS.values())):
        idx = [k for k, i in enumerate(items) if i["split"] == "val" and i["type"] in TYPES and CLS[SIDS[i["accept"][0]]] == c]
        if len(idx) < 30: out[c] = g; continue
        w = np.zeros(len(idx))
        for t in TYPES:
            m = np.array([items[k]["type"] == t for k in idx])
            if m.sum(): w[m] = 1.0 / m.sum() / len(TYPES)
        out[c] = lam * wthr(s[idx], w / w.sum(), x) + (1 - lam) * g
    return out
def evaluate(P, items, PC=None, mode="p", ph=None, name="", per_class=False):
    s = scores(P, items, PC, mode); th = thresholds(s, items)
    TI = {x: np.full(len(items), th[x]) for x in th}
    if per_class:
        for x in th:
            ct = class_thresholds(s, items, x); TI[x] = np.array([ct[CLS[SIDS[i["accept"][0]]]] for i in items])
    R = {"name": name, "mode": mode, "thr": {str(k): v for k, v in th.items()}}
    sel = lambda f: np.array([k for k, i in enumerate(items) if f(i)])
    def pos(nm): return sel(lambda i: i["split"] == "test" and i["type"] == "pos" and i["name"].endswith(nm))
    sets = {"T1c": sel(lambda i: i["split"] == "test" and i["type"] == "pos" and "WEB_" in i["name"]), "T1c_r001": pos("wh_r001"), "T1c_j001": pos("wh_j001"), "H_child": pos("H_child"), "H_adult": pos("H_adult"),
            "V_web": sel(lambda i: i["split"] == "val" and i["type"] == "pos" and "WEB" in i["name"]), "CHK": pos("CHK"), "V_hil": sel(lambda i: i["split"] == "val" and i["type"] == "pos" and "H_" in i["name"])}
    for nm, ix in sets.items():
        top = np.argsort(-P[ix, :47], 1); t1 = np.array([top[j, 0] in items[k]["accept"] for j, k in enumerate(ix)]); t3 = np.array([any(a in items[k]["accept"] for a in top[j, :3]) for j, k in enumerate(ix)])
        d = {"n": int(len(ix)), "top1": float(t1.mean()), "top1_ci": boot(lambda i: t1[i].mean(), len(t1), 300), "top3": float(t3.mean()), "flag_not_clean": float((P[ix, 47] > 0.5).mean())}
        for x in (0.10, 0.05): c = s[ix] > TI[x][ix]; d[f"ac@{int(x*100)}"] = float(c.mean()); d[f"ac@{int(x*100)}_ci"] = boot(lambda i: c[i].mean(), len(c), 300)
        R[nm] = d
    R["neg"] = {}
    names = sorted({i["name"] for i in items if i["split"] == "test" and i["type"] != "pos"})
    groups = {n: sel(lambda i, n=n: i["name"] == n) for n in names}
    groups["LN_ALL"] = sel(lambda i: i["split"] == "test" and i["type"] == "LN"); groups["AV_ALL"] = sel(lambda i: i["split"] == "test" and i["type"] == "AV"); groups["NEAR_ALL"] = sel(lambda i: i["split"] == "test" and i["type"] == "NEAR")
    groups["ART_ALL"] = sel(lambda i: i["split"] == "test" and i["type"] == "ART"); groups["JUG_ALL"] = sel(lambda i: i["split"] == "test" and i["type"] == "JUG")
    for n, ix in groups.items():
        d = {"n": int(len(ix))}
        for x in (0.10, 0.05): d[f"aw@{int(x*100)}"] = float((s[ix] > TI[x][ix]).mean())
        d["flagged_not_clean"] = float((P[ix, 47] > 0.5).mean()); R["neg"][n] = d
    for x in (0.10, 0.05):
        R[f"macro_aw@{int(x*100)}"] = float(np.mean([R["neg"][g + "_ALL"][f"aw@{int(x*100)}"] for g in TYPES]))
        R[f"ln_reject@{int(x*100)}"] = 1 - R["neg"]["LN_ALL"][f"aw@{int(x*100)}"]
        # honest check: also what AW the validation set itself shows
    if ph is not None:
        pp, py = ph; top = np.argsort(-pp[:, :47], 1); rng = np.random.default_rng(11); part = np.array([SIDS.index(NEAR_KEYS[SIDS[y]][rng.integers(len(NEAR_KEYS[SIDS[y]]))]) for y in py])
        R["child_phones"] = {"n": int(len(py)), "top1": float((top[:, 0] == py).mean()), "top3": float((top[:, :3] == py[:, None]).any(1).mean())}
        for x in (0.10, 0.05): R["child_phones"][f"ac@{int(x*100)}"] = float((pp[np.arange(len(py)), py] > th[x]).mean()); R["child_phones"][f"near_aw@{int(x*100)}"] = float((pp[np.arange(len(py)), part] > th[x]).mean())
    return R
if __name__ == "__main__":
    name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "p"; pcls = len(sys.argv) > 3 and sys.argv[3] == "cls"; Z = np.load(os.path.join(V7, "preds", name + ".npz")); items = load_pack()
    R = evaluate(Z["probs"], items, Z["pc"] if "pc" in Z.files else None, mode, (Z["ph_probs"], Z["ph_y"]) if "ph_probs" in Z.files else None, name, pcls)
    json.dump(R, open(os.path.join(V7, "preds", f"{name}.{mode}{'.cls' if pcls else ''}.metrics.json"), "w"), indent=1)
    f = lambda d, k: f"{d[k]*100:.0f}"
    print(f"{name}[{mode}{'/cls' if pcls else ''}] T1c top1 {f(R['T1c'],'top1')} top3 {f(R['T1c'],'top3')} AC10 {f(R['T1c'],'ac@10')} AC5 {f(R['T1c'],'ac@5')} | Hchild top1 {f(R['H_child'],'top1')} AC10 {f(R['H_child'],'ac@10')} | Hadult top1 {f(R['H_adult'],'top1')} | macroAW10 {R['macro_aw@10']*100:.0f} AW5 {R['macro_aw@5']*100:.0f} LNrej10 {R['ln_reject@10']*100:.0f} | "
          + " ".join(f"{g}:{R['neg'][g+'_ALL']['aw@10']*100:.0f}" for g in TYPES) + f" | SS {R['neg']['test:N:ln_soundscript']['aw@10']*100:.0f} | childPh {f(R['child_phones'],'top1')}")
