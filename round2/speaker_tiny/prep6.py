"""Round 4: canonical re-cut of the stop clips. items5.pkl -> items6.pkl.
Why: in the r3 training data a stop clip has 0-250 ms of silence before the sound, the burst sits 20-250 ms after the clip start (sd 70-340 ms), and some clips are 1 s+.
A regression model that only knows (sound, length) then learns the average of many burst positions: a smeared half-burst.
Rule per clip of a stop / affricate sound: onset = first 5 ms frame above -35 dB re peak (or a voiced frame above -40 dB); end = last frame above -35 dB before the first
silence gap longer than 120 ms after the onset (so a second event is cut away); clip = [onset - 30 ms, end + 40 ms], 5 ms fade in, 25 ms fade out; peak set to 0.8.
usage: python prep6.py [--sids ...]"""
import pickle, sys, os, numpy as np, collections
sys.path.insert(0, "../speaker_r4/scripts"); import stopfeat
SR = 22050
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]
LEAD, TAIL, GAP, THR = 30, 40, 120, -35.0


def recut(y):
    pk = float(np.abs(y).max()) + 1e-9
    fr, hop = stopfeat._frames(y, SR); env = 20 * np.log10(np.sqrt((fr ** 2).mean(1) + 1e-12) / pk + 1e-9); hm = 5.0
    act = env > THR
    if not act.any(): return None
    s = int(np.argmax(act)); e = s; gap = 0
    for i in range(s, len(env)):
        if env[i] > THR: e = i; gap = 0
        else:
            gap += hm
            if gap > GAP: break
    a = max(0, int((s * hm - LEAD) * SR / 1000)); b = min(len(y), int(((e + 1) * hm + 10 + TAIL) * SR / 1000))
    z = y[a:b].copy()
    nin = int(0.005 * SR); nout = int(0.025 * SR)
    z[:nin] *= np.linspace(0, 1, nin); z[-nout:] *= np.linspace(1, 0, nout)
    return (z * (0.8 / (np.abs(z).max() + 1e-9))).astype(np.float32)


if __name__ == "__main__":
    d = pickle.load(open("data/items5.pkl", "rb")); n = collections.Counter(); drop = 0
    for it in d["items"]:
        if it["sid"] in STOPS and it["split"] != "excluded":
            z = recut(it["wav"])
            if z is None or len(z) < 0.08 * SR or len(z) > 0.65 * SR: it["split"] = "dropped" if it["split"] == "train" else it["split"]; drop += 1; continue
            it["wav_old"] = None; it["wav"] = z; it["recut"] = True; n[it["sid"]] += 1
    pickle.dump(d, open("data/items6.pkl", "wb")); print("recut", dict(n), "dropped", drop)
    tr = [i for i in d["items"] if i["split"] == "train"]
    for s in STOPS:
        L = [len(i["wav"]) / SR * 1000 for i in tr if i["sid"] == s]
        print(s, len(L), "length ms mean/sd/min/max", round(np.mean(L)), round(np.std(L)), round(min(L)), round(max(L)))
