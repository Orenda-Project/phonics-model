"""Phone-ised robustness rows (evaluation / calibration only; never training).  (2026-12-19)  nice -n 10 python -I build_ph.py
t2_ph  = deterministic phone-ised copies (300-3400 Hz, 8 kHz mu-law, white noise 15 dB SNR, level 0.5, padded to 2 s with a random lead) of the CLEAN T2 consonant rows of T1c and chk_vc (types pos / AV / SCHWA): the 'clean no-vowel' labels are trustworthy (T1c web speakers, ear-approved voice conversions) and the AV/SCHWA rows are known vowel tails.
cal_ph = the same chain applied (different seed) to the CLEAN CAL rows (VAL speakers: pos/NEAR/RAND/AV/ART/SCHWA, consonant and vowel asks) so d can be re-fitted on phone-like rows without T2.
Row format = t2_rows (id, stratum, set, cond='phone', type, wave, ask, correct, spk, src, accept, nf, ro, tag).  Writes listener_v9/t2/{t2_ph_rows,cal_ph_rows}.pkl"""
import os, sys, pickle, json, numpy as np
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; sys.path.insert(0, V9 + "/scripts")
import build_av as B
SIDS = json.load(open(R + "/listener_v7/export/sids.json")); iscons = lambda a: SIDS[a].startswith(("stop", "cons", "digraph", "extra"))
def feat(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400
    e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); return nf, float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c))
def conv(rows, sel, seed, tag):
    rng = np.random.default_rng(seed); out = []
    for r in rows:
        if not sel(r): continue
        w = B.phonise(r["wave"], rng, fixed=True, pad_to=2.0); d = dict(r); d["wave"] = w; d["cond"] = "phone"; d["stratum"] = tag + "_" + r["stratum"]; d["nf"], d["ro"] = feat(w); d["id"] = tag + "_" + r["id"]; out.append(d)
    return out
t2 = pickle.load(open(V9 + "/t2/t2_rows.pkl", "rb")); cal = pickle.load(open(V9 + "/t2/cal_rows.pkl", "rb"))
a = conv(t2, lambda r: r["stratum"] in ("t1c", "chk_vc") and r["cond"] == "clean" and r["type"] in ("pos", "AV", "SCHWA") and iscons(r["ask"]), 41, "ph")
b = conv(cal, lambda r: r["cond"] == "clean", 43, "ph")
pickle.dump(a, open(V9 + "/t2/t2_ph_rows.pkl", "wb")); pickle.dump(b, open(V9 + "/t2/cal_ph_rows.pkl", "wb"))
import collections; print("t2_ph", len(a), collections.Counter((r["stratum"], r["type"]) for r in a)); print("cal_ph", len(b), collections.Counter(r["type"] for r in b))
