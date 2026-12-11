"""Synthesis settings sweep + scoring for one Piper ONNX. venv-a on spark, CPU.
  synth_score.py sweep ONNX NAME [--ids ids2.json]   -> out/NAME/sweep.json, settings.json (per-class noise, per-sound length scale chosen by measurement)
  synth_score.py final ONNX NAME [--settings F]       -> out/NAME/seed{0,1,2}/{sid}_r2.wav + table.json (measures vs reference) [then run critic]
Reference = round 1 measurements (ref_diag1.json): training clips (converted) and unconverted real clips per sound."""
import json, os, sys, csv, argparse, itertools, numpy as np, onnxruntime as ort, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measures import *
R = os.path.expanduser("~/kamal/phonics-model"); SP = f"{R}/round2/speaker_piper"
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("onnx"); ap.add_argument("name"); ap.add_argument("--ids", default="ids2.json"); ap.add_argument("--settings"); ap.add_argument("--sr", type=int, default=0)
ap.add_argument("--nseed", type=int, default=3); ap.add_argument("--fixed-ls", action="store_true")
a = ap.parse_args()
ids = json.load(open(f"{SP}/scripts/{a.ids}")); ref = json.load(open(f"{SP}/scripts/ref_diag1.json"))["summ"]
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
OUT = f"{SP}/out/{a.name}"; os.makedirs(OUT, exist_ok=True)
sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
cfgsr = json.load(open(a.onnx + ".json"))["audio"]["sample_rate"]
def synth(i, ns, ls, nw, seed=0):
    np.random.seed(seed)
    y = sess.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32)})[0].squeeze().astype(np.float32)
    if cfgsr != SR: y = librosa.resample(y, orig_sr=cfgsr, target_sr=SR)
    return y
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"}
def grp(sid):
    if sid in UNV: return "unvoiced_fric"
    return inv[sid]["class"]
def band(sid): lo, hi = [float(x) for x in inv[sid]["gate_band_s"].split("-")]; return lo, hi
def target_dur(sid):
    lo, hi = band(sid); return float(np.clip(ref["train_converted"][sid]["dur"], lo, hi))
def loss(sid, m, sv):
    c = inv[sid]["class"]; T = ref["train_converted"][sid]; Rl = ref["real_train_src"][sid]; V = ref["real_val"][sid]
    vf_ref = np.mean([T["voiced_frac"], Rl["voiced_frac"], V["voiced_frac"]]); L = {}
    L["voic"] = abs(m["voiced_frac"] - vf_ref) / 0.3
    if c in ("vowel", "continuant", "voiced_fricative", "stop_like"): L["hnr"] = max(0.0, np.mean([Rl["hnr_db"], T["hnr_db"]]) - m["hnr_db"]) / 6
    if c == "vowel" and T.get("F1") and m.get("F1") == m.get("F1"): L["form"] = abs(np.log(m["F1"] / T["F1"])) / 0.2 + abs(np.log(m["F2"] / T["F2"])) / 0.15
    elif c != "vowel": L["spec"] = abs(np.log(m["cog_hz"] / np.mean([T["cog_hz"], V["cog_hz"]]))) / 0.4 + abs(m["hi4k"] - np.mean([T["hi4k"], V["hi4k"]])) / 0.2
    L["seed"] = sv / 100.0
    return L, float(sum(L.values()))
def run_sound(sid, ns, nw, ls=1.0, seeds=3):
    ys = [synth(ids[sid], ns, ls, nw, s) for s in range(seeds)]
    ms = [measure(y) for y in ys]; mf = [mfcc_seq(y) for y in ys]
    sv = float(np.mean([mcd(x, y) for x, y in itertools.combinations(mf, 2)])) if seeds > 1 else 0.0
    m = {k: float(np.nanmean([x.get(k, np.nan) for x in ms])) for k in ("dur", "voiced_frac", "hnr_db", "cog_hz", "hi4k", "F1", "F2", "flat", "lead_s", "tail_s", "attack_s", "decay_s", "rms_db", "peak")}
    return m, sv, ys
if a.mode == "sweep":
    NS = [0.0, 0.1, 0.2, 0.3, 0.45, 0.667]; NW = [0.0, 0.1, 0.3]; res = {}
    for ns, nw in itertools.product(NS, NW):
        for sid in ids:
            m, sv, _ = run_sound(sid, ns, nw); l, tot = loss(sid, m, sv); res[f"{ns}|{nw}|{sid}"] = {"m": m, "seedvar": sv, "loss": l, "total": tot}
        print("ns", ns, "nw", nw, "mean loss", round(np.mean([res[f"{ns}|{nw}|{s}"]["total"] for s in ids]), 3), flush=True)
    classes = sorted({grp(s) for s in ids}); st = {"class": {}, "ls": {}}
    for c in classes:
        ss = [s for s in ids if grp(s) == c]
        best = min(itertools.product(NS, NW), key=lambda p: np.mean([res[f"{p[0]}|{p[1]}|{s}"]["total"] for s in ss]))
        st["class"][c] = {"ns": best[0], "nw": best[1], "loss": float(np.mean([res[f"{best[0]}|{best[1]}|{s}"]["total"] for s in ss]))}
    for sid in ids:
        c = st["class"][grp(sid)]; d = res[f"{c['ns']}|{c['nw']}|{sid}"]["m"]["dur"]
        st["ls"][sid] = float(np.clip(target_dur(sid) / max(d, 0.05), 0.5, 4.0))
    json.dump(res, open(f"{OUT}/sweep.json", "w")); json.dump(st, open(f"{OUT}/settings.json", "w"), indent=1)
    print({c: (v["ns"], v["nw"], round(v["loss"], 2)) for c, v in st["class"].items()})
else:
    st = json.load(open(a.settings or f"{OUT}/settings.json")); table = {}
    for sid in ids:
        c = st.get("sound", {}).get(sid) or st["class"][grp(sid)]; ls = st["ls"].get(sid, 1.0)
        m, sv, ys = run_sound(sid, c["ns"], c["nw"], ls, a.nseed); l, tot = loss(sid, m, sv)
        # second pass of length: correct once more so the final duration lands on target
        d = m["dur"]; tgt = target_dur(sid)
        if abs(d - tgt) > 0.08 and not a.fixed_ls: ls2 = float(np.clip(ls * tgt / max(d, 0.05), 0.5, 4.0)); st["ls"][sid] = ls2; m, sv, ys = run_sound(sid, c["ns"], c["nw"], ls2, a.nseed); l, tot = loss(sid, m, sv)
        for k, y in enumerate(ys):
            os.makedirs(f"{OUT}/seed{k}", exist_ok=True); y = y / (np.abs(y).max() + 1e-9) * 0.8 if False else y
            sf.write(f"{OUT}/seed{k}/{sid}_r2.wav", y, SR)
        table[sid] = {"m": m, "seedvar": sv, "loss": l, "total": tot, "target_dur": tgt, "ls": st["ls"].get(sid, 1.0), "ns": c["ns"], "nw": c["nw"]}
    json.dump(st, open(f"{OUT}/settings_final.json", "w"), indent=1); json.dump(table, open(f"{OUT}/table.json", "w"), indent=1)
    print("mean total loss", round(np.mean([t["total"] for t in table.values()]), 3), "mean |dur-target|", round(np.mean([abs(t["m"]["dur"] - t["target_dur"]) for t in table.values()]), 3))
