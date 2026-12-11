"""Pairwise measurement: converted clip vs its own source clip. Run on spark in vcreview/ with ../.venv-a.

  python scripts/vc_measure.py pairs.jsonl out.jsonl

pairs.jsonl rows: {"id", "sid", "model", "voice", "src", "conv"}  (paths to wav files)
Per clip we measure (same function for src and conv): duration, lead/trail silence, spectral centre of gravity,
high-band energy share, voicing fraction, HNR, burst rise, release length, vowel tail, F1/F2 at the midpoint,
wav2vec2 phoneme posteriors (kept in a cache for the DTW content distance).
Measurements are not a verdict. Nobody has listened to these clips except the owner.
"""
import sys, os, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "critic", "_repo", "eval"))
import gates  # eval/gates.py (measure, spectrum, load)
import librosa, soundfile as sf, parselmouth, torch

SR = gates.SR
INV = {}
import csv
for r in csv.DictReader(open(os.path.join(HERE, "..", "critic", "_repo", "inventory", "en.tsv"), encoding="utf-8"), delimiter="\t"):
    INV[r["sid"]] = r["class"]
FRIC = {"cons-s", "cons-f", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh", "cons-h"}
VOICED_FRIC = {"cons-v", "cons-z", "digraph-th-voiced", "digraph-zh"}
STOPS = {s for s, c in INV.items() if c in ("stop", "stop_like")}
VOWELS = {s for s in INV if INV[s] == "vowel"} | {"schwa"}

HF = os.path.expanduser("~/kamal/phonics-model/hf-cache")
_w2v = None


def w2v():
    global _w2v
    if _w2v is None:
        from transformers import Wav2Vec2ForCTC
        os.environ["HF_HUB_OFFLINE"] = "1"
        name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
        m = Wav2Vec2ForCTC.from_pretrained(name, cache_dir=os.path.join(HF, "hub")).cuda().eval().half()
        vp = [p for p in __import__("glob").glob(os.path.join(HF, "hub", "models--facebook--wav2vec2-lv-60-espeak-cv-ft", "snapshots", "*", "vocab.json"))][0]
        vocab = json.load(open(vp))
        _w2v = (m, {v: k for k, v in vocab.items()})
    return _w2v


def trim16(path):
    y, _ = librosa.load(path, sr=16000, mono=True)
    env = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(env + 1e-9)
    act = np.where(db > db.max() - 40)[0]
    a, b = max(0, act[0] * 160 - 800), min(len(y), act[-1] * 160 + 400 + 800)
    y = y[a:b]
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    return np.pad(y, (0, max(0, 4000 - len(y))))


def posteriors(path, cache):
    key = hashlib.md5(f"{os.path.abspath(path)}|{os.stat(path).st_size}|{os.stat(path).st_mtime_ns}".encode()).hexdigest()
    cp = os.path.join(cache, key + ".npy")
    if os.path.exists(cp):
        return np.load(cp)
    m, _ = w2v()
    y = trim16(path)
    x = torch.tensor((y - y.mean()) / (y.std() + 1e-7), dtype=torch.float16).cuda()[None]
    with torch.no_grad():
        lg = m(x).logits[0].float()
    P = torch.softmax(lg, -1).cpu().numpy()
    np.save(cp, P)
    return P


def decode(P, id2tok):
    ids = P.argmax(1)
    out, prev = [], -1
    for i in ids:
        if i != prev and id2tok[int(i)] not in ("<pad>", "<s>", "</s>", "<unk>", "|"):
            out.append(id2tok[int(i)])
        prev = i
    return " ".join(out)


def clipfeat(path, sid):
    """Spectral and voicing measures use the LOUD part (within 20 dB of the peak): the converters add a quiet noise floor around
    the sound (about -70 dB) and the source has digital silence, so the 35 dB rule of eval/gates.py would count that noise as sound."""
    y = gates.load(path)
    m = gates.measure(y)
    e = m["env"]
    pk = m["peak_env"]
    on20 = np.where(e > pk - 20)[0]
    i0, i1 = int(on20[0]), int(on20[-1])
    t0, t1 = i0 * gates.HOP / SR, (i1 * gates.HOP + gates.FRAME) / SR
    seg = y[i0 * gates.HOP: i1 * gates.HOP + gates.FRAME]
    f, P = gates.spectrum(seg)
    tot = P.sum() + 1e-12
    r = {"total": m["total"], "lead35": float(m["t0"]), "trail35": float(m["trail"]), "dur35": float(m["dur"]),
         "dur20": float(t1 - t0), "lead20": float(t0), "trail20": float(m["total"] - t1),
         "floor_db": float(np.percentile(e, 10) - pk),
         "head_db": float(e[: int(0.1 * SR / gates.HOP)].max() - pk),  # loudest 5 ms frame in the first 100 ms of the file, dB re the peak (start artifact)
         "cog": float((f * P).sum() / tot), "hf3": float(P[f > 3000].sum() / tot), "hf4": float(P[f > 4000].sum() / tot),
         "lo1": float(P[f < 1000].sum() / tot), "rms_db": float(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9))}
    # voicing inside the loud part
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    pit = snd.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    f0, t = pit.selected_array["frequency"], pit.xs()
    ins = (t >= t0) & (t <= t1)
    v = f0[ins] > 0 if ins.any() else np.zeros(1, bool)
    r["voiced"] = float(v.mean())
    tail = (t >= t1 - 0.3 * (t1 - t0)) & (t <= t1)
    r["tail_voiced"] = float((f0[tail] > 0).mean()) if tail.any() else 0.0
    hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75)
    hv, th = hnr.values[0], hnr.xs()
    vv = np.interp(t[ins][v], th, hv) if v.any() else np.array([])
    r["hnr"] = float(vv.mean()) if len(vv) else None
    n0 = int(len(seg) * 0.7)
    f2, P2 = gates.spectrum(seg[n0:])
    r["tail_hf3"] = float(P2[f2 > 3000].sum() / (P2.sum() + 1e-12))
    # stops: burst = biggest 20 ms rise of the 5 ms energy curve, with the curve floored 50 dB under the peak
    ef = np.maximum(e, pk - 50)
    rise = ef[4:] - ef[:-4]
    j = int(np.argmax(rise))
    r["burst_rise"] = float(rise.max())
    loud = np.where(ef[j:] > pk - 20)[0]
    r["release_s"] = float((loud[-1] if len(loud) else 0) * gates.HOP / SR)
    r["flatness"] = float(librosa.feature.spectral_flatness(y=np.pad(seg, (0, max(0, 1024 - len(seg)))), n_fft=1024, hop_length=256).mean())
    if sid in VOWELS:
        try:
            fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500, window_length=0.03)
            a, b = t0 + 0.35 * (t1 - t0), t0 + 0.65 * (t1 - t0)
            ts = np.arange(a, b, 0.01)
            r["F1"] = float(np.nanmedian([fm.get_value_at_time(1, x) for x in ts]))
            r["F2"] = float(np.nanmedian([fm.get_value_at_time(2, x) for x in ts]))
        except Exception:
            r["F1"] = r["F2"] = None
    return r


def headdb(path):
    y = gates.load(path)
    n = max(1, 1 + (len(y) - gates.FRAME) // gates.HOP)
    idx = np.arange(gates.FRAME)[None, :] + gates.HOP * np.arange(n)[:, None]
    e = 20 * np.log10(np.sqrt((np.pad(y, (0, max(0, idx.max() + 1 - len(y))))[idx] ** 2).mean(1)) + 1e-9)
    return float(e[: int(0.1 * SR / gates.HOP)].max() - e.max())


def dtw_cost(A, B):
    A, B = np.sqrt(A), np.sqrt(B)
    D, wp = librosa.sequence.dtw(X=A.T, Y=B.T, metric="cosine")
    return float(D[-1, -1] / len(wp))


def bag(P, blank=0):
    # non-blank mean posterior (which phones were heard), pad token is index 0 in this vocab
    q = P[:, 1:].copy()
    q = q / (q.sum(1, keepdims=True) + 1e-9)
    w = 1 - P[:, 0]
    return (q * w[:, None]).sum(0) / (w.sum() + 1e-9)


def js(p, q):
    p, q = p + 1e-9, q + 1e-9
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum())


def main():
    pairs = [json.loads(l) for l in open(sys.argv[1])]
    out = sys.argv[2]
    cache = os.path.join(HERE, "..", "work", "post_cache")
    os.makedirs(cache, exist_ok=True)
    _, id2 = w2v()
    srcs = {}
    for p in pairs:
        srcs[p["src"]] = p["sid"]
    Psrc = {s: posteriors(s, cache) for s in srcs}
    rows = []
    for p in pairs:
        s, c = p["src"], p["conv"]
        fs, fc = clipfeat(s, p["sid"]), clipfeat(c, p["sid"])
        if p.get("conv_raw"):  # c is a cleaned copy (first 0.13 s zeroed); the start artifact level comes from the raw file
            fc["head_db"] = headdb(p["conv_raw"])
        Pc = posteriors(c, cache)
        r = dict(p)
        r["S"], r["C"] = fs, fc
        r["dtw_self"] = dtw_cost(Psrc[s], Pc)
        r["js_self"] = js(bag(Psrc[s]), bag(Pc))
        r["dec_src"], r["dec_conv"] = decode(Psrc[s], id2), decode(Pc, id2)
        # yardstick: same converted clip against the sources of OTHER sounds (same sid excluded)
        others = [(s2, sid2) for s2, sid2 in srcs.items() if sid2 != p["sid"]]
        d_oth = np.array([dtw_cost(Psrc[s2], Pc) for s2, _ in others])
        j_oth = np.array([js(bag(Psrc[s2]), bag(Pc)) for s2, _ in others])
        r["dtw_other_median"], r["dtw_other_min"] = float(np.median(d_oth)), float(d_oth.min())
        r["js_other_median"] = float(np.median(j_oth))
        r["dtw_rank"] = int(1 + (d_oth < r["dtw_self"]).sum())  # 1 = own source is closer than every other-sound source
        r["nearest_other_sid"] = others[int(d_oth.argmin())][1]
        rows.append(r)
        print(p["id"], round(r["dtw_self"], 3), round(r["dtw_other_median"], 3), flush=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
