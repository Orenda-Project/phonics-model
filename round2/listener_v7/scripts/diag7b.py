"""diag part 2: duplicates, bursts, T1c length + band-limit effect, crop-to-0.6s effect on T1c / 40 clips / ear clips (big model, clean thresholds, target 0.1)"""
import os, sys, json, hashlib, pickle, numpy as np, soundfile as sf, scipy.signal as ss
sys.argv = ["x"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag7.py")).read().split("tab = []")[0])
print("duplicate audio (same decoded 16k md5):", {})
h = {}
for r in rows: h.setdefault(hashlib.md5(np.round(r["w"][:8000] * 1000).astype(np.int16).tobytes()).hexdigest(), []).append(r["id"])
print({k[:6]: v for k, v in h.items() if len(v) > 1})
def bursts(w):
    e = np.sqrt(np.convolve(w ** 2, np.ones(800) / 800, "same")[::160]); e = e / (e.max() + 1e-9); pk, _ = ss.find_peaks(e, height=0.35, distance=15); return len(pk)
print("energy bursts per clip (>35% of max, >=0.15 s apart):", {r["id"]: bursts(prep(r["w"])) for r in rows})
pk = pickle.load(open(os.path.join(V7, "work", "pairs7.pkl"), "rb"))
t1 = [r for r in pk if r["set"] == "T1c" and r["cond"] == "clean" and r["type"] == "pos"]; ear = [r for r in pk if r["set"] == "ear"]
print("T1c pos clean n", len(t1), "median trimmed s", np.median([len(r["wave"]) / 16000 for r in t1]), " pcoll median", np.median([r["trimmed"] for r in rows]), " ear median", np.median([len(r["wave"]) / 16000 for r in ear]))
def crop(p, s=0.6):
    if len(p) <= s * 16000: return p
    c = int(np.argmax(np.convolve(p ** 2, np.ones(1600), "same"))); a = max(0, c - int(s * 8000)); return p[a:a + int(s * 16000)]
lp = lambda w, f: ss.sosfilt(ss.butter(6, f, "lp", fs=16000, output="sos"), w).astype(np.float32)
def run(name, sets, fn):
    out = {}
    for sn, rr in sets.items():
        a = [big(fn(r["wave"]), SIDS[r["ask"]]) for r in rr]
        if sn == "ear":
            cor = [x for x, r in zip(a, rr) if r["verdict"] == "correct"]; clo = [x for x, r in zip(a, rr) if r["verdict"] == "close"]; wr = [x for x, r in zip(a, rr) if r["verdict"] == "wrong"]
            out[sn] = "correct %.0f / close %.0f / wrong %.0f" % tuple(100 * np.mean([x[1] for x in g]) for g in (cor, clo, wr))
        else: out[sn] = "%.0f" % (100 * np.mean([x[1] for x in a])) + " top1 %.0f" % (100 * np.mean([x[2][0] == SIDS[r["ask"]] for x, r in zip(a, rr)]))
    print(name, out, flush=True)
S = {"T1c pos clean (acc / top1)": t1, "ear": ear}
run("as scored (prep'd clip)", S, lambda w: w)
run("lowpass 3 kHz", S, lambda w: prep(lp(w, 3000)))
run("lowpass 2 kHz", S, lambda w: prep(lp(w, 2000)))
run("crop 0.6 s around loudest", S, lambda w: crop(w))
a = [big(crop(prep(r["w"])), r["sid"]) for r in rows]; print("pcoll 40 crop 0.6:", sum(x[1] for x in a), "top1", sum(x[2][0] == r["sid"] for x, r in zip(a, rows)))
a = [big(prep(r["w"]), r["sid"]) for r in rows]; print("pcoll 40 as prep:", sum(x[1] for x in a), "top1", sum(x[2][0] == r["sid"] for x, r in zip(a, rows)))
