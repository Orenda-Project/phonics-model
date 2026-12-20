#!/usr/bin/env python
"""bake3_judge.py - FROZEN blind judge for speaker take selection (bake3).

usage:
  bake3_judge.py BLINDDIR OUT.json            # BLINDDIR/<sid>/X.wav, Y.wav  -> verdicts in X / Y / tie
  bake3_judge.py --validate OUT.json --takes NAME=DIR [NAME=DIR ...]   # measure validation (bar only + take dirs)
  bake3_judge.py --layer-sweep                 # human-only sound-ID hit rate per layer set (used once to pick LAYERS)

Measures
 (a) WavLM base plus (CPU), mean of hidden layers LAYERS, frames z-scored with stats of all human bar frames.
     Every clip: mono -> 16 kHz -> DC removed -> trimmed (frame RMS > peak-35 dB) -> unit variance -> 0.1 s zero pad
     both sides; only frames whose centre lies in the trimmed audio are kept.
     d(clip, clip) = 0.5 * cosine distance of mean-pooled frames + 0.5 * DTW (cosine cost, / path length).
     D(take, sound) = mean of d over the sound's HUMAN bar clips (rumi synthetic=false + dataset, minus processed
     'held' clips). Lower = closer to humans.
 (b) tail-vowel detector, logic copied unchanged from scripts/tailvowel10.py (its HOLD list). Lower tail_db = better.
Decision rule: see decide_a / decide_b / decide_overall. Constants below are frozen (set from the noise floor
of human-vs-human comparisons, before any real comparison was seen).
"""
import os, sys, json, hashlib, argparse, itertools
from pathlib import Path

D = Path(__file__).resolve().parent.parent
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(D / "res/bake3/hf"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np, soundfile as sf, librosa, torch

BAR = D / "res/bake3/bar"
MODEL_ID = "microsoft/wavlm-base-plus"

# ---------------- FROZEN CONSTANTS ----------------
SR = 16000
LAYERS = (1, 2, 3)       # chosen once by --layer-sweep on HUMAN clips only (sound-ID hit rate); see report
TRIM_DB = 35.0           # trim: keep from first to last frame with RMS > peak RMS - 35 dB
PAD_S = 0.10             # zero pad on both sides before WavLM
W_POOL, W_DTW = 0.5, 0.5
MARGIN_REL = 0.13        # (a) noise margin: median |rel gap| (0.128, 88 pairs) between two human clips of one sound
                         #     measured against the rest of that sound's bar (--validate, 2026-12-20)
CLEAR_REL = 0.26         # (a) "clear" loss = 2 x MARGIN_REL (~p75 of the same human-pair gaps)
TAIL_WIN_DB = 3.0        # (b) win gap
TAIL_CLEAR_DB = 6.0      # (b) clear loss
MIN_HUMAN = 2            # fewer human bar clips -> unreliable measure
MIN_HUMAN_ID = 0.5       # sound's human clips must be identified (leave-one-out) at >= this rate, else unreliable
EXCLUDE_KINDS = {"held"} # dataset clips lengthened by pitch-period loop / vocoder stretch: not a pure human recording
# ---------------------------------------------------

# ---- (b) copied verbatim from scripts/tailvowel10.py (not modified) ----
HOLD = "cons-m cons-n digraph-ng cons-l cons-r cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-zh digraph-th-voiced".split()
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet"}
def tail(p, sid):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y; sr = 22050
    a = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; z = y[a[0]:a[-1] + 1]
    S = np.abs(librosa.stft(z, n_fft=512, hop_length=128)) ** 2; fr = librosa.fft_frequencies(sr=sr, n_fft=512)
    mid_band = S[(fr >= 300) & (fr <= 3000)].sum(0); low = S[fr < 300].sum(0) + 1e-9; hi = S[fr > 3000].sum(0) + 1e-9
    r = 10 * np.log10(mid_band / (low + hi) + 1e-9); n = len(r)
    if n < 8: return None, None
    t = r[int(n * .7):].mean() - r[int(n * .3):int(n * .7)].mean()
    lv = 0.0
    if sid in UNV:
        f0, v, _ = librosa.pyin(z, fmin=70, fmax=400, sr=sr, frame_length=1024, hop_length=256); lv = float(v[int(len(v) * .6):].mean())
    return round(float(t), 1), round(lv, 2)
# ------------------------------------------------------------------------


def load_bar():
    """sid -> list of human clip paths (all sounds in the manifest kept, even with 0 clips)."""
    m = json.load(open(BAR / "manifest.json"))["sounds"]
    bar = {}
    for v in m:
        hs = [x["file"] for x in v.get("rumi", []) if x.get("synthetic") is False]
        hs += [x["file"] for x in v.get("dataset", []) if x.get("kind") not in EXCLUDE_KINDS]
        bar[v["sid"]] = [str(BAR / f) for f in hs if (BAR / f).exists()]
    return bar


def prep(path):
    y, sr = sf.read(path, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = y - y.mean()
    fl, hop = 256, 64
    if len(y) < fl: y = np.pad(y, (0, fl - len(y)))
    rms = librosa.feature.rms(y=y, frame_length=fl, hop_length=hop, center=False)[0]
    db = 20 * np.log10(rms + 1e-9); on = np.where(db > db.max() - TRIM_DB)[0]
    z = y[on[0] * hop: on[-1] * hop + fl]
    z = z / (z.std() + 1e-7)
    pad = int(PAD_S * SR)
    return np.pad(z, (pad, pad)).astype(np.float32), pad, len(z)


class Embedder:
    def __init__(self):
        from transformers import WavLMModel
        torch.set_num_threads(4)
        self.m = WavLMModel.from_pretrained(MODEL_ID).eval()
        self.cache = {}

    def raw(self, path):
        """all hidden states (13, T, 768) for in-audio frames."""
        if path in self.cache: return self.cache[path]
        x, pad, n = prep(path)
        with torch.no_grad():
            hs = self.m(torch.from_numpy(x)[None], output_hidden_states=True).hidden_states
        H = torch.stack(hs)[:, 0].numpy()  # (13, T, 768)
        T = H.shape[1]; c = np.arange(T) * 320 + 200
        keep = np.where((c >= pad) & (c <= pad + n))[0]
        if len(keep) == 0: keep = np.array([int(np.argmin(np.abs(c - (pad + n / 2))))])
        self.cache[path] = H[:, keep]
        return self.cache[path]

    def frames(self, path, layers=LAYERS):
        return self.raw(path)[list(layers)].mean(0)


class Space:
    """frame normaliser (z-score from all human bar frames) + distances, for one layer set."""
    def __init__(self, emb, bar, layers=LAYERS):
        self.emb, self.layers = emb, layers
        allf = np.concatenate([emb.frames(p, layers) for ps in bar.values() for p in ps])
        self.mu, self.sd = allf.mean(0), allf.std(0) + 1e-6
        self.memo = {}

    def F(self, p):
        k = ("F", p)
        if k not in self.memo:
            f = (self.emb.frames(p, self.layers) - self.mu) / self.sd
            f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
            g = f.mean(0); g = g / (np.linalg.norm(g) + 1e-9)
            self.memo[k] = (f, g)
        return self.memo[k]

    def d(self, a, b):
        k = (a, b) if a < b else (b, a)
        if k not in self.memo:
            fa, ga = self.F(a); fb, gb = self.F(b)
            pool = 1 - float(ga @ gb)
            C = 1 - fa @ fb.T
            Dm, wp = librosa.sequence.dtw(C=C)
            dtw = float(Dm[-1, -1] / len(wp))
            self.memo[k] = (W_POOL * pool + W_DTW * dtw, pool, dtw)
        return self.memo[k]

    def D(self, p, clips):
        return float(np.mean([self.d(p, h)[0] for h in clips])) if clips else None


def human_id(space, bar):
    """leave-one-out: is each human clip closer to its own sound's other human clips than to any other sound's bar?"""
    per = {}
    for s, hs in bar.items():
        if len(hs) < 2: continue
        hits = []
        for h in hs:
            own = space.D(h, [x for x in hs if x != h])
            oth = [space.D(h, b) for t, b in bar.items() if t != s and b]
            hits.append(int(own < min(oth)))
        per[s] = float(np.mean(hits))
    return per


def take_id(space, bar, path, sid):
    """rank of own sound (1 = closest) among all sounds with >=1 human clip."""
    if not bar.get(sid): return None
    ds = sorted((space.D(path, b), t) for t, b in bar.items() if b)
    return 1 + [t for _, t in ds].index(sid)


def unreliable_sounds(space, bar, sids):
    hid = human_id(space, bar); out = {}
    for s in sids:
        r = []
        n = len(bar.get(s, []))
        if s not in bar: r.append("sound not in bar manifest")
        if n < MIN_HUMAN: r.append(f"only {n} human bar clip(s)")
        elif hid.get(s, 0) < MIN_HUMAN_ID: r.append(f"human leave-one-out sound-ID {hid.get(s, 0):.2f} < {MIN_HUMAN_ID}")
        if r: out[s] = r
    return out, hid


# ---------------- decision rule (frozen) ----------------
def decide_a(dX, dY, perX, perY):
    """returns (verdict, rel, nX, nY, clear_loser). rel > 0 means X closer."""
    if dX is None or dY is None: return "tie", None, 0, 0, None
    rel = (dY - dX) / ((dX + dY) / 2)
    nX = sum(a < b for a, b in zip(perX, perY)); nY = sum(b < a for a, b in zip(perX, perY)); n = len(perX)
    v, clear = "tie", None
    if rel > MARGIN_REL and nX > n / 2: v = "X"
    if -rel > MARGIN_REL and nY > n / 2: v = "Y"
    if v == "X" and rel > CLEAR_REL: clear = "Y"
    if v == "Y" and -rel > CLEAR_REL: clear = "X"
    return v, rel, nX, nY, clear


def decide_b(tX, tY):
    """returns (verdict, gap) ; gap = tY - tX (positive -> X has the lower, better tail)."""
    if tX is None or tY is None: return "n/a", None
    gap = round(tY - tX, 1)
    if gap >= TAIL_WIN_DB: return "X", gap
    if -gap >= TAIL_WIN_DB: return "Y", gap
    return "tie", gap


def decide_overall(a, b, gap):
    other = {"X": "Y", "Y": "X"}
    if a in ("X", "Y"):
        if b == other[a] and abs(gap) >= TAIL_WIN_DB: return "tie"
        return a
    if b in ("X", "Y"): return b
    return "tie"
# --------------------------------------------------------


def sha(p): return hashlib.sha1(open(p, "rb").read()).hexdigest()


def judge(blind, out):
    bar = load_bar(); emb = Embedder(); sp = Space(emb, bar)
    sids = sorted(x.name for x in Path(blind).iterdir() if (x / "X.wav").exists() and (x / "Y.wav").exists())
    unrel, hid = unreliable_sounds(sp, bar, sids)
    res = {}
    for s in sids:
        X, Y = str(Path(blind) / s / "X.wav"), str(Path(blind) / s / "Y.wav")
        hs = bar.get(s, []); r = {"n_human": len(hs), "human_id_rate": hid.get(s)}
        r["identical"] = sha(X) == sha(Y)
        perX = [sp.d(X, h) for h in hs]; perY = [sp.d(Y, h) for h in hs]
        dX = float(np.mean([p[0] for p in perX])) if hs else None
        dY = float(np.mean([p[0] for p in perY])) if hs else None
        av, rel, nX, nY, clear = decide_a(dX, dY, [p[0] for p in perX], [p[0] for p in perY])
        r["a"] = {"dist_X": dX, "dist_Y": dY, "rel_gap_Xcloser": rel, "margin": MARGIN_REL,
                  "clips_closer_X": int(nX), "clips_closer_Y": int(nY),
                  "pool_X": float(np.mean([p[1] for p in perX])) if hs else None,
                  "pool_Y": float(np.mean([p[1] for p in perY])) if hs else None,
                  "dtw_X": float(np.mean([p[2] for p in perX])) if hs else None,
                  "dtw_Y": float(np.mean([p[2] for p in perY])) if hs else None,
                  "own_rank_X": take_id(sp, bar, X, s), "own_rank_Y": take_id(sp, bar, Y, s),
                  "verdict_raw": av}
        a_ok = s not in unrel
        r["a"]["verdict"] = av if a_ok else "tie"
        if s in HOLD:
            tX, lvX = tail(X, s); tY, lvY = tail(Y, s)
            bv, gap = decide_b(tX, tY)
            r["b"] = {"tail_db_X": tX, "tail_db_Y": tY, "late_voiced_X": lvX, "late_voiced_Y": lvY, "gap_db_Xbetter": gap, "verdict": bv}
        else:
            bv, gap = "n/a", None; r["b"] = None
        ov = decide_overall(r["a"]["verdict"], bv, gap)
        cw = []
        if a_ok and clear: cw.append(clear)
        if gap is not None and abs(gap) >= TAIL_CLEAR_DB: cw.append("Y" if gap > 0 else "X")
        if r["identical"]: ov, cw = "tie", []
        r["overall"] = ov; r["clearly_worse"] = sorted(set(cw))
        r["unreliable_measure"] = unrel.get(s)
        res[s] = r
    rel_s = [s for s in sids if s not in unrel]
    summ = {k: {v: sum(res[s]["overall"] == v for s in grp) for v in ("X", "Y", "tie")}
            for k, grp in (("reliable", rel_s), ("unreliable", sorted(unrel)))}
    meta = {"frozen": {k: globals()[k] for k in ("SR", "LAYERS", "TRIM_DB", "PAD_S", "W_POOL", "W_DTW", "MARGIN_REL",
                                                  "CLEAR_REL", "TAIL_WIN_DB", "TAIL_CLEAR_DB", "MIN_HUMAN", "MIN_HUMAN_ID")},
            "exclude_kinds": sorted(EXCLUDE_KINDS), "blinddir": str(blind), "n_sounds": len(sids),
            "summary_overall": summ, "unreliable_measure": unrel}
    json.dump({"meta": meta, "sounds": res}, open(out, "w"), indent=1)
    print(json.dumps(meta["summary_overall"]))
    for s in sids:
        r = res[s]; a = r["a"]; b = r["b"] or {}
        print(f"{s:18s} n={r['n_human']} a:{a['verdict']:3s}({a['verdict_raw']}) rel={a['rel_gap_Xcloser'] if a['rel_gap_Xcloser'] is None else round(a['rel_gap_Xcloser'],3)} "
              f"{a['clips_closer_X']}/{a['clips_closer_Y']}  b:{b.get('verdict','n/a')} gap={b.get('gap_db_Xbetter')}  -> {r['overall']}"
              f"{'  worse:'+','.join(r['clearly_worse']) if r['clearly_worse'] else ''}{'  UNRELIABLE' if r['unreliable_measure'] else ''}")


def validate(out, takes):
    bar = load_bar(); emb = Embedder(); sp = Space(emb, bar)
    hid = human_id(sp, bar)
    nclip = sum(len(bar[s]) for s in hid)
    hits = sum(round(hid[s] * len(bar[s])) for s in hid)
    rep = {"human_id": {"per_sound": hid, "clips": nclip, "hits": hits, "rate": hits / nclip}}
    # noise floor 1: leave-one-out distance of each human clip to the rest of its own bar
    loo = {s: [sp.D(h, [x for x in hs if x != h]) for h in hs] for s, hs in bar.items() if len(hs) >= 2}
    cv = {s: float(np.std(v) / np.mean(v)) for s, v in loo.items() if len(v) >= 3}  # n=2 is symmetric (cv 0)
    # noise floor 2: two human clips as X/Y against the remaining bar (sounds with >=3 clips)
    gaps = []
    for s, hs in bar.items():
        for h1, h2 in itertools.combinations(hs, 2):
            R = [x for x in hs if x not in (h1, h2)]
            if not R: continue
            a, b = sp.D(h1, R), sp.D(h2, R); gaps.append(abs(a - b) / ((a + b) / 2))
    g = np.array(gaps)
    rep["noise"] = {"loo_dist": {s: [round(x, 4) for x in v] for s, v in loo.items()},
                    "loo_cv_median": float(np.median(list(cv.values()))), "loo_cv_p90": float(np.percentile(list(cv.values()), 90)),
                    "human_pair_relgap_n": len(g), "median": float(np.median(g)), "p25": float(np.percentile(g, 25)),
                    "p75": float(np.percentile(g, 75)), "p90": float(np.percentile(g, 90))}
    # noise floor 3: jackknife over bar clips of the X-vs-Y relative gap for the first two take dirs
    if len(takes) >= 2:
        jk = []
        for s, hs in bar.items():
            pa, pb = str(Path(takes[0][1]) / f"{s}.wav"), str(Path(takes[1][1]) / f"{s}.wav")
            if len(hs) < 3 or not (os.path.exists(pa) and os.path.exists(pb)): continue
            rels = []
            for h in hs:
                R = [x for x in hs if x != h]; a, b = sp.D(pa, R), sp.D(pb, R); rels.append((b - a) / ((a + b) / 2))
            jk.append(max(rels) - min(rels))
        rep["noise"]["jackknife_relgap_range_median"] = float(np.median(jk)); rep["noise"]["jackknife_n_sounds"] = len(jk)
    rep["takes"] = {}
    for name, d in takes:
        ranks = {}
        for s, hs in bar.items():
            p = Path(d) / f"{s}.wav"
            if p.exists() and hs: ranks[s] = take_id(sp, bar, str(p), s)
        rep["takes"][name] = {"own_rank": ranks, "hit_rate": float(np.mean([r == 1 for r in ranks.values()])),
                              "top3_rate": float(np.mean([r <= 3 for r in ranks.values()])), "n": len(ranks),
                              "dist_to_own_bar": {s: sp.D(str(Path(d) / f"{s}.wav"), bar[s]) for s in ranks}}
    unrel, _ = unreliable_sounds(sp, bar, sorted(bar))
    rep["unreliable_measure"] = unrel
    json.dump(rep, open(out, "w"), indent=1)
    print("human ID", rep["human_id"]["hits"], "/", nclip, round(rep["human_id"]["rate"], 3))
    print("noise", {k: rep["noise"].get(k) for k in ("loo_cv_median", "loo_cv_p90", "human_pair_relgap_n", "p25", "median", "p75", "p90",
                                                     "jackknife_relgap_range_median", "jackknife_n_sounds")})
    for n, t in rep["takes"].items(): print("take ID", n, t["n"], "hit", round(t["hit_rate"], 3), "top3", round(t["top3_rate"], 3))
    print("unreliable", json.dumps(unrel))


def layer_sweep():
    bar = load_bar(); emb = Embedder()
    for L in [(1, 2, 3), (3, 4, 5), (4, 5, 6), (6, 7, 8), (9, 10, 11), (3, 4, 5, 6, 7, 8), (6,), (8,), (12,)]:
        sp = Space(emb, bar, L); hid = human_id(sp, bar)
        n = sum(len(bar[s]) for s in hid); h = sum(round(hid[s] * len(bar[s])) for s in hid)
        print(L, f"{h}/{n} = {h / n:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="*")
    ap.add_argument("--validate"); ap.add_argument("--takes", nargs="*", default=[])
    ap.add_argument("--layer-sweep", action="store_true")
    a = ap.parse_args()
    if a.layer_sweep: layer_sweep()
    elif a.validate: validate(a.validate, [t.split("=", 1) for t in a.takes])
    else:
        if len(a.args) != 2: sys.exit(__doc__)
        judge(a.args[0], a.args[1])
