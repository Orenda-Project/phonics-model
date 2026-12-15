#!/usr/bin/env python
"""Safe, mild, label-preserving augmentation for isolated phonics sounds.
Reads speaker_r10 mix data READ-ONLY, writes only inside aug_safe/.
usage: augment.py [--selftest] [--target 60] [--maxper 6] [--cap 3000] [--seed 1234]
Pitch/tempo use Praat PSOLA (parselmouth 'Change gender', formant ratio 1.0 = formants kept)."""
import os, sys, json, csv, hashlib, argparse, collections
import numpy as np, soundfile as sf
from scipy.signal import fftconvolve, lfilter

os.environ.setdefault("OMP_NUM_THREADS", "2")
R = os.path.expanduser("~/kamal/phonics-model/round2")
SRC = R + "/speaker_r10/data/mix"
OUT = R + "/aug_safe"
ALONE = 250
# --- sound classes -------------------------------------------------------
UNVOICED_FRIC = {"cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h"}
VOICED_FRIC = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}      # treated with extra care too
STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "digraph-ch", "stop-j", "extra-x", "extra-qu"}
def klass(s):
    if s in UNVOICED_FRIC: return "unvoiced_fricative"
    if s in VOICED_FRIC: return "voiced_fricative"
    if s in STOPS: return "stop"
    return "normal"
# per-class allowed ranges: pitch semitones (abs), tempo, eq dB, gain dB, reverb prob
RANGES = {
    "normal":             dict(pitch=(0.5, 1.5), tempo=(0.92, 1.08), eq=2.0, p_pitch=.6, p_tempo=.6, p_eq=.4, p_rev=.25),
    "stop":               dict(pitch=(0.5, 1.0), tempo=(0.96, 1.04), eq=2.0, p_pitch=.5, p_tempo=.5, p_eq=.4, p_rev=.25),
    "voiced_fricative":   dict(pitch=(0.5, 0.5), tempo=(0.96, 1.04), eq=1.0, p_pitch=.3, p_tempo=.5, p_eq=.4, p_rev=.25),
    "unvoiced_fricative": dict(pitch=None,       tempo=(0.96, 1.04), eq=1.0, p_pitch=0,  p_tempo=.5, p_eq=.4, p_rev=.25),
}
GAIN = (-6.0, 3.0); PEAK_MAX = 0.98

def load_ids():
    ids = json.load(open(R + "/speaker_piper/scripts/ids2.json"))
    inv = {" ".join(map(str, [v[0], v[1], ALONE, 0] + v[2:])): k for k, v in ids.items()}
    return ids, inv

def unique_clips():
    ids, inv = load_ids(); seen = {}
    for l in open(SRC + "/metadata_iso.csv"):
        l = l.strip()
        if not l: continue
        f, s, p = l.split("|")
        if f not in seen: seen[f] = (s, p, inv[p])
    return seen

# --- DSP ----------------------------------------------------------------
def rbj_shelf(sr, f0, gain_db, high):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / sr; cw, sw = np.cos(w), np.sin(w); S = 1.0
    al = sw / 2 * np.sqrt((A + 1 / A) * (1 / S - 1) + 2); sq = 2 * np.sqrt(A) * al
    if high:
        b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
    return np.array(b) / a[0], np.array(a) / a[0]

def eq_tilt(y, sr, tilt_db):
    """tilt: +x = brighter (high shelf +x/2 at 3 kHz, low shelf -x/2 at 300 Hz), total tilt ~= x dB."""
    b, a = rbj_shelf(sr, 3000, tilt_db / 2, True); y = lfilter(b, a, y)
    b, a = rbj_shelf(sr, 300, -tilt_db / 2, False); return lfilter(b, a, y)

def reverb(y, sr, rt60, drr_db, rng):
    n = int(sr * 0.3); t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60); tail[: int(.003 * sr)] = 0
    tail *= 10 ** (drr_db / 20) / (np.sqrt((tail ** 2).sum()) + 1e-12)   # tail energy = drr_db rel. to direct (delta, energy 1)
    ir = tail.copy(); ir[0] += 1.0
    return fftconvolve(y, ir)[: len(y)]

def pitch_shift(y, sr, semitones):
    """formant-preserving pitch shift via Praat PSOLA (Manipulation, formants untouched). Deterministic.
    (Praat's duration tier is NOT deterministic run to run, so tempo is done separately.)"""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    m = call(snd, "To Manipulation", 0.01, 75, 600)
    pt = call(m, "Extract pitch tier")
    if call(pt, "Get number of points") < 3: return None
    call(pt, "Multiply frequencies", snd.xmin, snd.xmax, float(2 ** (semitones / 12)))
    call([pt, m], "Replace pitch tier")
    out = call(m, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    return out

def tempo_change(y, tempo):
    import librosa
    return librosa.effects.time_stretch(y.astype(np.float32), rate=float(tempo), n_fft=512, hop_length=128)

def centroid(y, sr):
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2; f = np.fft.rfftfreq(len(y), 1 / sr)
    return float((f * S).sum() / (S.sum() + 1e-12))

def rms_db(y): return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))

def draw_params(rng, cls, used):
    r = RANGES[cls]
    for _ in range(50):
        p = dict(pitch_st=0.0, tempo=1.0, eq_db=0.0, reverb=None, gain_db=round(float(rng.uniform(*GAIN)), 2))
        if r["pitch"] and rng.random() < r["p_pitch"]:
            m = rng.uniform(*r["pitch"]); p["pitch_st"] = round(float(m * rng.choice([-1, 1])), 2)
        if rng.random() < r["p_tempo"]: p["tempo"] = round(float(rng.uniform(*r["tempo"])), 3)
        if rng.random() < r["p_eq"]:
            p["eq_db"] = round(float(rng.uniform(.5, 1) * r["eq"] * rng.choice([-1, 1])), 2)
        if rng.random() < r["p_rev"]:
            p["reverb"] = dict(rt60=round(float(rng.uniform(.1, .25)), 3), drr_db=round(float(rng.uniform(-22, -14)), 1))
        changed = p["pitch_st"] != 0 or abs(p["tempo"] - 1) > .01 or p["eq_db"] != 0 or p["reverb"]
        key = (p["pitch_st"] > 0, p["pitch_st"] < 0, p["tempo"] > 1, p["eq_db"] > 0, bool(p["reverb"]))
        if changed and key not in used: used.add(key); return p
    return p

def seed_for(base, name, k):
    return int(hashlib.sha1(f"{base}|{name}|{k}".encode()).hexdigest()[:8], 16)

def make_variant(y, sr, cls, params, rng_seed):
    rng = np.random.default_rng(rng_seed); x = y.astype(np.float32)
    if abs(params["tempo"] - 1) > 1e-3: x = tempo_change(x, params["tempo"])
    if params["pitch_st"] != 0:
        x2 = pitch_shift(x, sr, params["pitch_st"])
        if x2 is None: params["pitch_st"] = 0.0; params["note"] = "pitch skipped: no f0"
        else: x = x2
    if params["eq_db"]: x = eq_tilt(x, sr, params["eq_db"]).astype(np.float32)
    if params["reverb"]: x = reverb(x, sr, params["reverb"]["rt60"], params["reverb"]["drr_db"], rng).astype(np.float32)
    g = 10 ** (params["gain_db"] / 20); pk = np.abs(x).max()
    ref_pk = np.abs(y).max()
    x = x / (pk + 1e-9) * ref_pk              # keep source peak, then apply gain (guard below)
    x = x * g
    pk = np.abs(x).max()
    if pk > PEAK_MAX: params["gain_db"] = round(float(params["gain_db"] + 20 * np.log10(PEAK_MAX / pk)), 2); x = x * (PEAK_MAX / pk)
    return x.astype(np.float32), params

def check(y, v, sr, cls, params):
    exp_len = len(y) / params["tempo"]; res = {}
    res["no_clip"] = bool(np.abs(v).max() <= 0.99)
    res["dur_ok"] = bool(abs(len(v) - exp_len) / exp_len <= 0.10)
    res["not_silent"] = bool(rms_db(v) > -45 and np.abs(v).max() > 0.05)
    dl = rms_db(v) - rms_db(y)
    res["loud_ok"] = bool(abs(dl - params["gain_db"]) <= 4.0 and np.isfinite(dl))
    c0, c1 = centroid(y, sr), centroid(v, sr)
    res["centroid_ratio"] = round(c1 / c0, 4)
    res["centroid_ok"] = bool(abs(c1 / c0 - 1) <= 0.08) if cls in ("unvoiced_fricative", "voiced_fricative") else True
    res["finite"] = bool(np.isfinite(v).all())
    res["pass"] = bool(all(res[k] for k in ("no_clip", "dur_ok", "not_silent", "loud_ok", "centroid_ok", "finite")))
    return res

def plan(clips, target, maxper, cap):
    by = collections.defaultdict(list)
    for f, (s, p, snd) in clips.items(): by[snd].append(f)
    per = {}
    for snd, fs in by.items():
        n = len(fs); per[snd] = int(min(maxper, max(1, np.ceil((target - n) / n))))
    tot = sum(per[s] * len(by[s]) for s in by)
    while tot > cap:   # shave the commonest sounds first
        s = max((s for s in per if per[s] > 1), key=lambda s: (len(by[s]), per[s]), default=None)
        if s is None: break
        per[s] -= 1; tot = sum(per[s] * len(by[s]) for s in by)
    return by, per

def run(target, maxper, cap, seed, outdir, only=None, limit=None):
    clips = unique_clips(); by, per = plan(clips, target, maxper, cap)
    os.makedirs(outdir + "/wavs", exist_ok=True)
    man = []; rej = collections.Counter(); n = 0
    for f, (spk, pids, snd) in sorted(clips.items()):
        if only and f not in only: continue
        if "reading" in spk.lower(): continue
        y, sr = sf.read(f"{SRC}/wavs/{f}", dtype="float32"); cls = klass(snd); used = set()
        for k in range(per[snd]):
            sd = seed_for(seed, f, k); rng = np.random.default_rng(sd)
            params = draw_params(rng, cls, used)
            v, params = make_variant(y, sr, cls, params, sd)
            chk = check(y, v, sr, cls, params)
            name = f"aug_{f[:-4]}_{k}.wav"
            rec = dict(file=name, source=f, speaker=spk, phoneme_ids=pids, sound=snd, klass=cls, seed=sd, params=params, checks=chk)
            if chk["pass"]:
                sf.write(f"{outdir}/wavs/{name}", v, sr, subtype="PCM_16")
            else:
                for kk, vv in chk.items():
                    if vv is False: rej[kk] += 1
            man.append(rec); n += 1
    return man, rej, per, by

def selftest():
    import tempfile
    clips = unique_clips(); pick = []
    for want in ("cons-s", "stop-t", "short-a"):
        pick.append(next(f for f, (s, p, snd) in sorted(clips.items()) if snd == want))
    outs = []
    for rep in range(2):
        d = tempfile.mkdtemp(prefix="selftest_", dir=OUT); man, rej, per, _ = run(60, 6, 3000, 1234, d, only=set(pick))
        h = {m["file"]: (hashlib.sha1(open(f"{d}/wavs/{m['file']}", "rb").read()).hexdigest() if m["checks"]["pass"] else "rejected", json.dumps(m["params"], sort_keys=True)) for m in man}
        outs.append(h)
        for m in man:
            if m["checks"]["pass"]:
                y, _ = sf.read(f"{d}/wavs/{m['file']}"); assert np.abs(y).max() < 1.0 and np.abs(y).max() <= 0.99, "clipping"
        import shutil; shutil.rmtree(d)
    assert outs[0] == outs[1], "not deterministic"
    assert len(outs[0]) > 3
    print("selftest OK:", len(outs[0]), "variants on", pick, "deterministic, no clipping")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--target", type=int, default=60); ap.add_argument("--maxper", type=int, default=6)
    ap.add_argument("--cap", type=int, default=3000); ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit(0)
    man, rej, per, by = run(a.target, a.maxper, a.cap, a.seed, OUT)
    with open(OUT + "/manifest_raw.jsonl", "w") as fo:
        for m in man: fo.write(json.dumps(m) + "\n")
    print("generated", len(man), "passed", sum(m["checks"]["pass"] for m in man), "rejects by check", dict(rej))
    print("per-clip variants:", {k: per[k] for k in sorted(per)})
