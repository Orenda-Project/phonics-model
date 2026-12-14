"""L2-ARCTIC (24 adult non-native speakers, human phone labels): cut phones whose label equals the canonical phone (Error flag 1) into a stage-1 style pack.
   Split = the label CSV split (train / dev->val / test), asserted speaker-disjoint. Hindi-L1 speakers are in it. Internal only (CC BY-NC).
   python -I l2_cut.py   (no GPU needed)"""
import os, sys, json, ast, collections, numpy as np, pandas as pd, soundfile as sf
KM = os.path.expanduser("~/kamal/phonics-model"); W = KM + "/round2/listener_v7/work"; sys.path.insert(0, KM + "/round2/listener_v4/scripts"); from v4lib import ARPA, ARPA_SEQ, PackWriter, SR
LAB = KM + "/data/kaggle/l2-arctic-labels"; WAV = KM + "/data/kaggle/l2-arctic/WAV/L2_arctic_WAV"; PADS = int(0.10 * SR); CAP = 30; FR = 0.02
spk_split = {}; rows = []
for f, sp in (("train", "train"), ("dev", "val"), ("test", "test")):
    d = pd.read_csv(f"{LAB}/{f}_time.csv")
    for _, r in d.iterrows():
        s = r.Path.split("/")[0]; assert spk_split.setdefault(s, sp) == sp, "speaker in two splits"; rows.append((s, sp, r))
w = PackWriter(W + "/l2arctic"); cap = collections.Counter(); cnt = collections.Counter(); stat = collections.Counter()
U = lambda p: p.upper().rstrip("012")
for s, sp, r in rows:
    fp = f"{WAV}/{s}_{r.Path.split('/')[-1]}"
    if not os.path.exists(fp): stat["missing_wav"] += 1; continue
    t = [list(x.items())[0] for x in ast.literal_eval(r.Canonical_time)]; e = ast.literal_eval(r.Error) if "Error" in r.index and isinstance(r.get("Error"), str) else None; ph = [U(p) for p in r.Canonical.split()]
    tr = r.Transcript.split()
    if e is None:   # dev/test csv have no flags: a phone counts as correct only when the transcript has the same length and the same phone there
        if len(tr) != len(ph): stat["no_flags"] += 1; continue
        e = [int(U(a) == b) for a, b in zip(tr, ph)]
    if not (len(t) == len(e) == len(ph)): stat["len_mismatch"] += 1; continue
    y, sr = sf.read(fp, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; assert sr == SR
    for j in range(len(ph)):
        for sid, pis in ([(ARPA.get(ph[j]), [j])] + ([(ARPA_SEQ.get((ph[j], ph[j + 1])), [j, j + 1])] if j + 1 < len(ph) else [])):
            if not sid: continue
            if any(e[i] != 1 for i in pis): stat["not_canonical"] += 1; continue
            s0, s1 = int(t[pis[0]][0][0] * FR * SR), int(t[pis[-1]][0][1] * FR * SR); a, b = max(0, s0 - int(.01 * SR)), min(len(y), s1 + int(.01 * SR))
            if b - a < 0.04 * SR or b - a > 0.8 * SR: stat["len_reject"] += 1; continue
            if cap[(s, sid)] >= CAP: continue
            cap[(s, sid)] += 1; seg = np.zeros((b - a) + 2 * PADS, np.float32); lo, hi = max(0, a - PADS), min(len(y), b + PADS); seg[lo - (a - PADS): lo - (a - PADS) + (hi - lo)] = y[lo:hi]
            w.add(seg, sid=sid, src="l2arctic", spk="l2_" + s, grp="adult", split=sp, core_off=PADS, core_len=b - a, utt=r.Path, score=2.0); cnt[sp] += 1
w.close(); st = dict(stat=dict(stat), clips=dict(cnt), speakers=spk_split, sounds=len({k[1] for k in cap})); json.dump(st, open(W + "/l2arctic.stats.json", "w"), indent=1); print("DONE", st)
