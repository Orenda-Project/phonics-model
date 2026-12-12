"""Round 4 quality tier. items6.pkl -> items7.pkl  (needs ../speaker_r4/quality_items.json from qitems.py)
 1. converted clips: keep only Seed-VC / Seed-VC f0 / OpenVoice clips with utmos >= UT, edge level <= -30 dB and hiss <= -48 dB (re active RMS); real clips are all kept (human, ReadingCraft, website round 1).
 2. hard gate on every kept clip: samples before onset-15 ms and after end+40 ms set to exact zero (the 'noise bed' in the silent parts is not a target), 10 ms ramps. Onset/end = first/last 5 ms frame above -45 dB re peak.
 3. --real_only: train on real clips only (variant); --shift: not applied here (done in training as light pitch/formant augmentation)
usage: python prep7.py [--ut 1.6] [--real_only] [--out data/items7.pkl]"""
import sys, pickle, json, argparse, numpy as np, collections
sys.path.insert(0, "../speaker_r4/scripts"); import stopfeat
ap = argparse.ArgumentParser(); ap.add_argument("--ut", type=float, default=1.6); ap.add_argument("--edge", type=float, default=-30); ap.add_argument("--hiss", type=float, default=-48); ap.add_argument("--real_only", action="store_true"); ap.add_argument("--anymethod", action="store_true"); ap.add_argument("--out", default="data/items7.pkl"); ap.add_argument("--in_", default="data/items6.pkl"); a = ap.parse_args()
SR = 22050; Q = json.load(open("../speaker_r4/quality_items.json"))


def gate(y, thr=-45.0, lead=15, tail=40):
    pk = np.abs(y).max() + 1e-9; fr, hop = stopfeat._frames(y, SR); env = 20 * np.log10(np.sqrt((fr ** 2).mean(1) + 1e-12) / pk + 1e-9)
    act = np.where(env > thr)[0]
    if len(act) == 0: return y
    s = max(0, int((act[0] * 5 - lead) * SR / 1000)); e = min(len(y), int(((act[-1] + 1) * 5 + 10 + tail) * SR / 1000))
    z = np.zeros_like(y); z[s:e] = y[s:e]; r = int(0.01 * SR)
    z[s:s + r] *= np.linspace(0, 1, min(r, e - s)) if e - s >= r else 1; z[max(s, e - r):e] *= np.linspace(1, 0, e - max(s, e - r))
    return z


d = pickle.load(open(a.in_, "rb")); drop = collections.Counter(); keep = collections.Counter()
for it in d["items"]:
    if it["split"] != "train": 
        if it["split"] in ("val", "take", "pair", "take_conv", "pair_conv") and len(it["wav"]) > 2205: it["wav"] = gate(it["wav"])
        continue
    q = Q.get(it["id"]); why = None
    if it["kind"] == "converted":
        if a.real_only: why = "real_only"
        elif it["method"] not in ("seedvc", "seedvc_f0", "openvoice") and not a.anymethod: why = "method"
        elif q is None and not a.anymethod: why = "no quality row"
        elif q is None: pass
        elif q["utmos"] < a.ut: why = "utmos"
        elif q["edge_db"] > a.edge: why = "edge level"
        elif q["hiss_db"] > a.hiss: why = "hiss"
    if why: it["split"] = "dropped_q"; drop[(it["kind"], why)] += 1; continue
    it["wav"] = gate(it["wav"]).astype(np.float32); keep[it["kind"]] += 1
print("kept", dict(keep), "dropped", dict(drop))
tr = [i for i in d["items"] if i["split"] == "train"]; c = collections.Counter(i["sid"] for i in tr)
print("train clips per sound: min", min(c.values()), "median", np.median(list(c.values())), "sounds under 6:", sorted(s for s, n in c.items() if n < 6)); print("stops:", {s: c[s] for s in ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]})
pickle.dump(d, open(a.out, "wb"))
