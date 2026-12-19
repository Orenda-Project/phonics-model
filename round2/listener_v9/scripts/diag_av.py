import os, sys, json, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/listener_v9/scripts")); det = sys.argv[1]; d = float(sys.argv[2])
import analyze_t2 as A
SIDS = json.load(open(A.V7 + "/export/sids.json")); ask = A.M["t2"]["ask"].astype(int); name = np.array([SIDS[a] for a in ask]); cons = np.array([s.startswith(("stop", "cons", "digraph", "extra")) for s in name])
pv = np.load(f"{A.T}/preds/AV_{det}__t2.npz")["pv"]; ty = A.TY2; st = A.ST2; cd = A.CD2
print("flagged (p>=d) rate by stratum/cond for CONSONANT asks, types pos/AV/SCHWA/NEAR/ART:")
for s in sorted(set(st)):
    for c in ("clean", "phone"):
        m = cons & (st == s) & (cd == c)
        if m.sum() == 0: continue
        print(f"  {s:8s} {c:5s} " + " ".join(f"{t}:{100*(pv[m&(ty==t)]>=d).mean():5.1f}(n{int((m&(ty==t)).sum())})" for t in ("pos", "AV", "SCHWA", "NEAR", "ART") if (m & (ty == t)).any()))
print("per sound, correct consonant clips: flagged %, mean pv; AV flagged %")
for sn in sorted(set(name[cons])):
    m = (name == sn) & (ty == "pos"); a = (name == sn) & (ty == "AV"); sc = (name == sn) & (ty == "SCHWA")
    if m.sum() >= 3: print(f"  {sn:18s} pos n{int(m.sum()):3d} flag {100*(pv[m]>=d).mean():5.1f}  AV {100*(pv[a]>=d).mean() if a.any() else float('nan'):5.1f}  SCHWA {100*(pv[sc]>=d).mean() if sc.any() else float('nan'):5.1f}")
print("same on cal / p7 (correct consonants flagged, AV flagged):")
for s in ("cal", "p7"):
    p = np.load(f"{A.T}/preds/AV_{det}__{s}.npz")["pv"]; a = A.M[s]["ask"].astype(int); cc = np.array([SIDS[x].startswith(("stop", "cons", "digraph", "extra")) for x in a]); t = A.M[s]["type"]; c = A.M[s]["cond"]
    for cond in ("clean", "phone"):
        m = cc & (c == cond); print(f"  {s} {cond}: pos {100*(p[m&(t=='pos')]>=d).mean():.1f} (n{int((m&(t=='pos')).sum())}) AV {100*(p[m&(t=='AV')]>=d).mean():.1f} SCHWA {100*(p[m&(t=='SCHWA')]>=d).mean() if (m&(t=='SCHWA')).any() else float('nan'):.1f}")
