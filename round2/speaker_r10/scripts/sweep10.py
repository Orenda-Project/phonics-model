"""Duration x noise sweep for hard sounds. usage: sweep10.py ONNX OUTDIR spk1,spk2 sid1,sid2,...  -> OUTDIR/clips.jsonl (rows carry dur/noise/nw/spk/seed); then score with score6 and run sweep10.py --report OUTDIR
Machine score only (v6); durations/noise are ordinary synthesis settings, not model changes."""
import sys, os, json, csv, numpy as np, onnxruntime as ort, soundfile as sf, collections
R = os.path.expanduser("~/kamal/phonics-model")
if sys.argv[1] == "--report":
    O = sys.argv[2]; rows = [json.loads(l) for l in open(f"{O}/s6.jsonl")]; meta = {json.loads(l)["row"]: json.loads(l) for l in open(f"{O}/clips.jsonl")}
    g = collections.defaultdict(list)
    SPF = sys.argv[3] if len(sys.argv) > 3 else ""
    for r in rows:
        m = meta[r["row"]]
        if SPF and m["spk"] != SPF: continue
        g[(m["sid"], m["tdur"], m["ns"], m["nw"])].append(r["v6_ver"])
    best = {}
    for (sid, d, ns, nw), v in g.items():
        if sid not in best or np.mean(v) > best[sid][0]: best[sid] = (float(np.mean(v)), d, ns, nw)
    base = {sid: np.mean(g[(sid, 0.12 if sid.startswith("stop") or sid == "digraph-ch" else 0.6, 0.8 if sid in ("cons-f","cons-s","digraph-sh","digraph-th-quiet","cons-h") else 0.3, 0.0)] or [np.nan]) for sid in best}
    json.dump({sid: {"dur": b[1], "ns": b[2], "nw": b[3], "v6": b[0]} for sid, b in best.items()}, open(f"{O}/best_settings{SPF and "_" + SPF}.json", "w"), indent=1)
    for sid, b in best.items(): print(f"{sid:18s} best v6 {b[0]:.2f} at dur {b[1]} noise {b[2]} nw {b[3]}  | default setting {base[sid]:.2f}")
    sys.exit()
ONNX, OUT, SPKS, SIDS = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True); OUT = os.path.abspath(OUT)
cfg = json.load(open(ONNX + ".json"))["speaker_id_map"]; ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json"))
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"]); rows = []
def syn(i, ns, ls, nw, spk, seed):
    np.random.seed(seed); return sess.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32), "sid": np.array([cfg[spk]], dtype=np.int64)})[0].squeeze().astype(np.float32)
def dur(y):
    ix = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; return (ix[-1] - ix[0]) / 22050 if len(ix) else 0.05
k = 0
for spk in SPKS.split(","):
    for sid in SIDS.split(","):
        b = ids[sid]; i = b[:2] + [250, 0] + b[2:]
        for ns, nw in ((0.3, 0.0), (0.667, 0.0), (0.8, 0.3), (1.0, 0.3)):
            d0 = max(dur(syn(i, ns, 1.0, nw, spk, 0)), 0.05)
            for td in (0.08, 0.12, 0.18, 0.25, 0.4, 0.6, 0.9):
                for seed in (0, 1):
                    y = syn(i, ns, float(np.clip(td / d0, 0.2, 8)), nw, spk, seed); p = f"{OUT}/c{k:05d}.wav"; k += 1
                    sf.write(p, y / (np.abs(y).max() + 1e-9) * 0.9, 22050, subtype="PCM_16"); rows.append({"row": os.path.basename(p), "sid": sid, "path": p, "tdur": td, "ns": ns, "nw": nw, "spk": spk, "seed": seed})
open(f"{OUT}/clips.jsonl", "w").write("\n".join(json.dumps(r) for r in rows) + "\n"); print(len(rows), "clips")
