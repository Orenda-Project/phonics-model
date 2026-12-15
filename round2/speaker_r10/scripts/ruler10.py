"""Better ruler: 4 speakers (vctk_p228 F, p236 F, p232 M, p237 M; p225 was used for tuning) x 3 repeats (fresh ORT noise each) x 47 sounds = 564 clips per checkpoint.
usage: ruler10.py synth ONNX TAG   (venv-piper) -> res/ruler/TAG/{clips.jsonl,*.wav}
       ruler10.py agg TAG [TAG2 ...]   (plain python) -> mean v6 prob per sound with SE over the 12 clips, overall mean, count of sounds with mean >= 0.380 (all / wrong-18 / other-29)"""
import sys, os, json, csv, statistics as st
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"
SPKS = os.environ["SPKS"].split(",") if os.environ.get("SPKS") else ["vctk_p228", "vctk_p236", "vctk_p232", "vctk_p237"]; REPS = int(os.environ.get("REPS", 3))
W18 = set("stop-p stop-ck stop-g cons-w extra-qu cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-th-voiced digraph-zh cons-h digraph-ng cons-l cons-r r-air".split())
if sys.argv[1] == "synth":
    import numpy as np, onnxruntime as ort, soundfile as sf
    ONNX, TAG = sys.argv[2:4]; OUT = f"{S}/res/ruler/{TAG}"; os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open(ONNX + ".json")); sm = cfg["speaker_id_map"]
    ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"], sess_options=ort.SessionOptions())
    UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"}; STOP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
    ded = os.path.basename(ONNX).startswith(("S", "T"))
    def syn(i, spk, ns, ls, nw):
        return sess.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32), "sid": np.array([spk], dtype=np.int64)})[0].squeeze().astype(np.float32)
    def dur(y):
        ix = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; return (ix[-1] - ix[0]) / 22050 if len(ix) else 0
    rows = []
    for sp in SPKS:
        for sid, base in ids.items():
            b = list(base); i = b[:2] + [250, 0] + b[2:]
            if ded: i = [1, 0, 170 + sorted(ids).index(sid), 0, 2]
            ns = 0.8 if sid in UNV else 0.3; T = 0.12 if sid in STOP else 0.7 if inv[sid]["class"] == "voiced_fricative" else 0.6
            ls = float(np.clip(T / max(dur(syn(i, sm[sp], ns, 1.0, 0.0)), 0.05), 0.2, 8.0))
            for r in range(REPS):
                y = syn(i, sm[sp], ns, ls, 0.0); p = f"{OUT}/{sp}_{r}_{sid}.wav"
                sf.write(p, y / (np.abs(y).max() + 1e-9) * 0.9, 22050, subtype="PCM_16"); rows.append({"row": f"{sp}_{r}_{sid}", "sid": sid, "path": p, "ls": ls, "dur": dur(y)})
    open(f"{OUT}/clips.jsonl", "w").write("\n".join(json.dumps(r) for r in rows) + "\n"); print("synth", TAG, len(rows))
elif sys.argv[1] == "voices":   # per-voice table from res/ruler/TAG/s6.jsonl
    import re
    d = f"{S}/res/ruler/{sys.argv[2]}"; by = {}
    for l in open(f"{d}/s6.jsonl"):
        x = json.loads(l); sp = re.match(r"^(.*)_\d_[^_]+$", x["row"]).group(1); by.setdefault(sp, {}).setdefault(x["sid"], []).append(x["v6_ver"])
    tab = []
    for sp, dd in by.items():
        m = {k: st.mean(v) for k, v in dd.items()}; tab.append((st.mean(m.values()), sp, sum(1 for v in m.values() if v >= .38), sum(1 for k, v in m.items() if k in W18 and v >= .38)))
    for mean, sp, n, w in sorted(tab, reverse=True): print(f"{sp:14s} mean_v6 {mean:.3f}  sounds>=0.38 {n}/47  wrong18 {w}/18")
else:
    for TAG in sys.argv[2:]:
        d = f"{S}/res/ruler/{TAG}"; by = {}
        for l in open(f"{d}/s6.jsonl"):
            x = json.loads(l); by.setdefault(x["sid"], []).append(x["v6_ver"])
        m = {k: st.mean(v) for k, v in by.items()}; se = {k: st.stdev(v) / len(v) ** .5 for k, v in by.items()}
        c = lambda f: sum(1 for k in m if f(k) and m[k] >= 0.380)
        ov = st.mean(m.values()); w = [m[k] for k in m if k in W18]; o = [m[k] for k in m if k not in W18]
        print(f"{TAG}: mean_v6 {ov:.3f} (SE over sounds {st.stdev(m.values())/len(m)**.5:.3f}; mean per-sound SE {st.mean(se.values()):.3f}) | sounds>=0.38: all {c(lambda k:1)}/47, wrong18 {c(lambda k:k in W18)}/18 (mean {st.mean(w):.3f}), other29 {c(lambda k:k not in W18)}/29 (mean {st.mean(o):.3f})")
        json.dump({"mean": m, "se": se}, open(f"{d}/agg.json", "w"))
