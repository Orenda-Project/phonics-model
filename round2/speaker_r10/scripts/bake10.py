"""Per-sound settings search for ONE voice. synth: grid of target durations x noise_scale x draws, noise_w 0 (durations deterministic). pick: best v6 clip per sound -> res/bake/TAG/best/<sid>.wav + best.json.
usage: bake10.py synth ONNX VOICE TAG (venv-piper) | bake10.py pick TAG (plain python, after score6 wrote res/bake/TAG/s6.jsonl)"""
import sys, os, json, csv, shutil, zlib
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"
if sys.argv[1] == "synth":
    import numpy as np, onnxruntime as ort, soundfile as sf
    ONNX, VOICE, TAG = sys.argv[2:5]; OUT = f"{S}/res/bake/{TAG}"; os.makedirs(OUT, exist_ok=True)
    sm = json.load(open(ONNX + ".json"))["speaker_id_map"]; spk = sm[VOICE]
    ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"]); ded = os.path.basename(ONNX).startswith(("S", "T"))
    STOP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
    FIX = ONNX.endswith("_fixnoise.onnx")   # explicit noise inputs: every clip is reproducible from (settings, seed)
    def syn(i, ns, ls, nw, seed=0):
        f = {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32), "sid": np.array([spk], dtype=np.int64)}
        if FIX: r = np.random.default_rng(seed); f["noise_z"] = r.standard_normal((1, 192, 2400)).astype(np.float32); f["noise_dp"] = r.standard_normal((1, 2, 400)).astype(np.float32)
        return sess.run(None, f)[0].squeeze().astype(np.float32)
    def dur(y):
        ix = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; return (ix[-1] - ix[0]) / 22050 if len(ix) else 0
    rows = []
    for sid, base in ids.items():
        b = list(base); i = [1, 0, 170 + sorted(ids).index(sid), 0, 2] if ded else b[:2] + [250, 0] + b[2:]
        d0 = max(dur(syn(i, 0.3, 1.0, 0.0)), 0.05)
        for T in ([0.08, 0.12, 0.18, 0.25] if sid in STOP else [0.35, 0.5, 0.7, 0.9, 1.2]):
            ls = float(np.clip(T / d0, 0.2, 8.0))
            for ns in (0.2, 0.5, 0.8):
                for k in range(4):
                    n = f"{sid}__T{T}_ns{ns}_d{k}"; seed = zlib.crc32(n.encode()); y = syn(i, ns, ls, 0.0, seed); p = f"{OUT}/{n}.wav"
                    sf.write(p, y / (np.abs(y).max() + 1e-9) * 0.9, 22050, subtype="PCM_16"); rows.append({"row": n, "sid": sid, "path": p, "ls": ls, "dur": T, "ns": ns, "draw": k, "seed": seed})
    open(f"{OUT}/clips.jsonl", "w").write("\n".join(json.dumps(r) for r in rows) + "\n"); print("synth", len(rows))
else:
    TAG = sys.argv[2]; D = f"{S}/res/bake/{TAG}"; meta = {json.loads(l)["row"]: json.loads(l) for l in open(f"{D}/clips.jsonl")}; best = {}
    for l in open(f"{D}/s6.jsonl"):
        x = json.loads(l)
        if x["sid"] not in best or x["v6_ver"] > best[x["sid"]]["v6_ver"]: best[x["sid"]] = x
    os.makedirs(f"{D}/best", exist_ok=True); out = {}
    for sid, x in best.items():
        shutil.copy(x["path"], f"{D}/best/{sid}.wav"); m = meta[x["row"]]; out[sid] = {"v6": round(x["v6_ver"], 3), "target_dur": m["dur"], "noise_scale": m["ns"], "noise_w": 0.0, "draw": m["draw"], "seed": m.get("seed"), "length_scale": round(m["ls"], 4)}
    json.dump(out, open(f"{D}/best.json", "w"), indent=1)
    with open(f"{D}/best/clips.jsonl", "w") as f:
        for sid, x in best.items(): f.write(json.dumps({"row": sid, "sid": sid, "path": f"{D}/best/{sid}.wav", "ls": 1.0, "dur": 0.0}) + "\n")
    v = [o["v6"] for o in out.values()]; print(f"{TAG}: chosen-by-v6 mean {sum(v)/len(v):.3f}, >=0.38 {sum(a >= .38 for a in v)}/47")
