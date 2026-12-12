"""How the r3 training data looks for stops: clip length, silence before the onset, burst position (spread), by sound. cwd = speaker_tiny"""
import pickle, sys, os, collections, numpy as np
sys.path.insert(0, "../speaker_r4/scripts"); import stopfeat
d = pickle.load(open("data/items5.pkl", "rb")); it = [i for i in d["items"] if i["split"] == "train"]
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]
for s in STOPS:
    L = [i for i in it if i["sid"] == s]; rows = []
    for i in L:
        y = i["wav"]; f = stopfeat.features(y, 22050)
        if not f: continue
        pk = np.abs(y).max(); on = int(np.argmax(np.abs(y) > 0.01 * pk)) / 22.05
        rows.append((len(y) / 22.05, on, f["burst_t"], f["burst_rise"], f["tail_ms"], f["dur"]))
    a = np.array(rows)
    print(f"{s:10s} n={len(L):3d} total_ms {a[:,0].mean():5.0f}±{a[:,0].std():4.0f}  onset(-40dB) {a[:,1].mean():5.0f}±{a[:,1].std():4.0f}  burst_t(from onset) {a[:,2].mean():5.0f}±{a[:,2].std():4.0f}  rise {a[:,3].mean():4.1f}  tail {a[:,4].mean():4.0f}  act {a[:,5].mean():4.0f}±{a[:,5].std():3.0f}  kinds {dict(collections.Counter(i['kind'] for i in L))}")
