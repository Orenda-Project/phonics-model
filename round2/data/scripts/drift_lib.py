"""Round 2: drift measures of a converted clip against its own source clip (reuses the measures of vcreview/scripts/vc_measure.py,
copied here so nothing in the sibling folders is written). Run with .venv-a on spark. Measurements and FLAGS only, never deletion.
Rules are the ones in vcreview/REPORT.md section 3 (item 3) and section 1.3 to 1.5."""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
ROOT = os.path.expanduser("~/kamal/phonics-model")
sys.path.insert(0, os.path.join(ROOT, "critic", "_repo", "eval"))
import gates, librosa, parselmouth

SR = gates.SR
FRIC_VOICELESS = {"cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h"}
FRIC_VOICED = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}
STOPLIKE = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch", "cons-w", "cons-y", "extra-qu", "extra-x"}
STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}


def clipfeat(path):
    y = gates.load(path)
    m = gates.measure(y)
    e = m["env"]; pk = m["peak_env"]
    on20 = np.where(e > pk - 20)[0]
    i0, i1 = int(on20[0]), int(on20[-1])
    t0, t1 = i0 * gates.HOP / SR, (i1 * gates.HOP + gates.FRAME) / SR
    seg = y[i0 * gates.HOP: i1 * gates.HOP + gates.FRAME]
    f, P = gates.spectrum(seg)
    tot = P.sum() + 1e-12
    r = {"total": float(m["total"]), "dur20": float(t1 - t0),
         "cog": float((f * P).sum() / tot), "hf3": float(P[f > 3000].sum() / tot)}
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    pit = snd.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    f0, t = pit.selected_array["frequency"], pit.xs()
    ins = (t >= t0) & (t <= t1)
    v = f0[ins] > 0 if ins.any() else np.zeros(1, bool)
    r["voiced"] = float(v.mean())
    ef = np.maximum(e, pk - 50)
    rise = ef[4:] - ef[:-4]
    r["burst_rise"] = float(rise.max()) if len(rise) else 0.0
    return r


def drift(sid, S, C, method):
    """-> (drift dict for the manifest, list of flags)."""
    flags = []
    d = {"voiced_src": round(S["voiced"], 3), "voiced_conv": round(C["voiced"], 3),
         "cog_src": round(S["cog"]), "cog_conv": round(C["cog"]),
         "hf3_src": round(S["hf3"], 3), "hf3_conv": round(C["hf3"], 3),
         "dur_src": round(S["dur20"], 3), "dur_conv": round(C["dur20"], 3),
         "dur_ratio": round(C["dur20"] / max(S["dur20"], 1e-3), 3),
         "burst_src": round(S["burst_rise"], 1), "burst_conv": round(C["burst_rise"], 1)}
    dv = C["voiced"] - S["voiced"]
    cogr = C["cog"] / max(S["cog"], 1.0)
    if sid in FRIC_VOICED:
        if C["voiced"] < 0.5 and S["voiced"] >= 0.5 or dv < -0.4:
            flags.append("lost_voicing")
        if C["hf3"] - S["hf3"] > 0.15:
            flags.append("gained_hiss")
    if sid in FRIC_VOICELESS:
        if cogr < 0.5 or (S["hf3"] - C["hf3"]) > 0.3:
            flags.append("lost_hiss")
        if dv > 0.4:
            flags.append("gained_voicing")
        if cogr > 1.5:
            flags.append("cog_shift")
    if sid in FRIC_VOICED and cogr > 1.5 and "gained_hiss" not in flags:
        flags.append("cog_shift")
    if sid in STOPS or sid in STOPLIKE:
        if d["dur_ratio"] > 1.25:
            flags.append("stop_longer" if sid in STOPS else "longer")
        if S["burst_rise"] >= 15 and C["burst_rise"] < 8 and sid in STOPS:
            flags.append("burst_weak")  # strict threshold: Praat/kNN/OpenVoice outputs sit near 10-13 dB on this noisy measure even when the burst is there
    elif d["dur_ratio"] > 1.25:
        flags.append("longer")
    if d["dur_ratio"] < 0.75:
        flags.append("shorter")
    if method == "chatterbox_vc" and sid in ({"cons-s"} | FRIC_VOICELESS):
        flags.append("chatterbox_on_fricative")  # known: Chatterbox VC turns s into a buzz (vcreview 1.4)
    return d, flags
