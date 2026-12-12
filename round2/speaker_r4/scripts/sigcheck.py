"""Signal checks for stops against the real clips. usage: sigcheck.py clips.jsonl [more.jsonl ...]   (spark, .venv-a)
Per row and stop sound: median active length, burst rise, release noise, voiced tail after the burst, voicing lead.
Pass rules (simple, from the real approved clips' ranges, see RESULTS.md): burst present = rise >= 8 dB; no vowel tail = voiced tail <= 100 ms (p t ck ch) or <= 160 ms (b d g j, real voiced stops
carry a short murmur; the real median is 100-190 ms); length = active 120-500 ms. Count of passes over the 8 stop/affricate sounds is printed per row."""
import sys, json, os, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import stopfeat
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]; VOICED = {"stop-b", "stop-d", "stop-g", "stop-j"}
rows = collections.defaultdict(dict)
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if r["sid"] in STOPS and r["row"] not in ("real_T1",):
            y, sr = stopfeat.load(r["path"]); ft = stopfeat.features(y, sr)
            if ft: rows[r["row"]].setdefault(r["sid"], []).append(ft)
def med(L, k): return float(np.median([x[k] for x in L]))
print(f"{'row':34s} {'burst':>6s} {'tail':>6s} {'len':>6s} | per row: median burst_rise dB / voiced tail ms / active ms / release ms ; passes (of 8): burst, tail, length")
res = {}
for row, d in rows.items():
    pb = pt = pl = 0; B = []; T = []; D = []; Rl = []
    for s in STOPS:
        L = d.get(s)
        if not L: continue
        b, t, du, rl = med(L, "burst_rise"), med(L, "tail_ms"), med(L, "dur"), med(L, "rel_ms"); B.append(b); T.append(t); D.append(du); Rl.append(rl)
        pb += b >= 8; pt += t <= (160 if s in VOICED else 100); pl += 120 <= du <= 500
    res[row] = (pb, pt, pl)
    print(f"{row:34s} {np.median(B):6.1f} {np.median(T):6.0f} {np.median(D):6.0f} | rel {np.median(Rl):4.0f} | pass burst {pb}/8 tail {pt}/8 length {pl}/8")
