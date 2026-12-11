"""Automatic gates v0 (PLAN.md section 8.1). Machines may REJECT, never approve:
a pass here is not approval. Each gate returns {gate, passed, value, note};
passed is True / False / None (None = not run or inconclusive).

  python eval/gates.py CLIP.wav SOUND_ID [--with-asr]
  python eval/gates.py --selftest
"""
import csv, os, re, sys
import numpy as np

GATES_VERSION = "v0"
SR = 22050
HOP, FRAME = 110, 441  # 5 ms hop, 20 ms frame

# Every number the gates use. "teacher ruling" = from the teacher; "guess" = ours, to be calibrated in M1.
T = {
    "stop_len_s": (0.30, 0.55),        # guess (teacher: "short"; bands widened in PLAN s3)
    "cont_len_s": (0.55, 0.90),        # guess (teacher: continuants "NOT 1-1.5 s"); also used for vowels
    "h_len_s": (0.35, 0.60),           # guess
    "active_db_below_peak": 35,        # guess: frames this far below the loudest frame count as silence
    "max_lead_s": 0.08,                # guess
    "end_cut_db": -20,                 # guess: last active frame louder than this (re peak) = cut, not decay
    "max_peak_dbfs": -3.0,             # guess
    "clip_peak": 0.999,                # guess: samples at or above this count as clipped
    "rms_dbfs": (-26.0, -14.0),        # guess: "about -20 dBFS" with +-6 dB
    "seg_db_below_peak": 20,           # guess
    "seg_gap_s": 0.05,                 # guess: a dip this long separates two segments
    "burst_rise_db": 15,               # guess: envelope jump within 20 ms (burst present)
    "release_max_frac": 0.40,          # guess (PLAN 8.1 gate 4): sustained part after the first 120 ms
    "voiced_min_frac": 0.85,           # guess (PLAN 8.1 gate 5)
    "hnr_min_db": 5.0,                 # guess
    "unvoiced_max_frac": 0.30,         # guess: "little periodicity"
    "tail_frac": 0.30,                 # guess: last 30% of the active part is "the tail"
    "tail_unvoiced_max": 0.30,         # guess: voiced share of the tail of an unvoiced fricative
    "tail_hf_min": 0.10,               # guess: share of tail power above 3 kHz for v, z, th-voiced, zh
    "hf_hz": 3000,                     # guess (PLAN: "above about 3 kHz")
    "s_cog_min_hz": 4500,              # guess ("well above 4 kHz", general phonetics, UNVERIFIED)
    "sh_cog_hz": (2300, 4300),         # guess ("about 2.5-4 kHz", widened)
    "h_voiced_max": 0.20,              # guess
    "h_flatness_min": 0.02,            # guess: broadband noise
    "f0_range": (75, 500),             # guess
}

LETTER_NAMES = set("""a ay b be bee c see sea d dee e ee ef eff f g gee h aitch j jay k kay l el ell m em n en
o oh p pee q cue queue r are s ess t tea tee u you v vee w x ex y why z zed zee eye i""".split())
# for these ids the letter name IS the target sound (a, e, i, o, oo), so the name test cannot apply
NAME_IS_SOUND = {"long-a", "long-e", "long-i", "long-o", "long-oo"}

FRIC_UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet"}
FRIC_V = {"cons-v", "cons-z", "digraph-th-voiced", "digraph-zh"}
# sounds that stay voiced the whole way (voiced stops b d g j are left out: they are mostly burst)
VOICED_CONT = {"cons-m", "cons-n", "digraph-ng", "cons-l", "cons-r", "cons-w", "cons-y"} | FRIC_V
UNVOICED = {"stop-p", "stop-t", "stop-ck", "digraph-ch", "cons-h"} | FRIC_UNV


def sound_class(sid):
    here = os.path.dirname(os.path.abspath(__file__))
    for r in csv.DictReader(open(os.path.join(here, "..", "inventory", "en.tsv"), encoding="utf-8"), delimiter="\t"):
        if r["sid"] == sid:
            return r["class"]
    raise KeyError(f"unknown sound id {sid}")


def load(path):
    import soundfile as sf, librosa
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def g(name, passed, value, note=""):
    if passed is not None:
        passed = bool(passed)
    if isinstance(value, np.generic):
        value = value.item()
    return {"gate": name, "passed": passed, "value": value, "note": note}


def measure(y):
    """Everything the gates need, computed once."""
    import parselmouth
    n = len(y)
    nf = max(1, 1 + (n - FRAME) // HOP)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(nf)[:, None]
    fr = np.pad(y, (0, max(0, idx.max() + 1 - n)))[idx]
    env = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
    peak_env = env.max()
    act = np.where(env > peak_env - T["active_db_below_peak"])[0]
    i0, i1 = act[0], act[-1]
    t0, t1 = i0 * HOP / SR, (i1 * HOP + FRAME) / SR
    seg = y[i0 * HOP: i1 * HOP + FRAME]
    m = {"env": env, "peak_env": peak_env, "i0": i0, "i1": i1, "t0": t0, "t1": t1, "dur": t1 - t0, "total": n / SR,
         "trail": n / SR - t1, "peak": float(np.abs(y).max()), "nclip": int((np.abs(y) >= T["clip_peak"]).sum()),
         "rms_db": 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9), "seg": seg}
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    lo, hi = T["f0_range"]
    pit = snd.to_pitch_ac(time_step=0.01, pitch_floor=lo, pitch_ceiling=hi)
    f0 = pit.selected_array["frequency"]
    t = pit.xs()
    hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=lo)
    hv = hnr.values[0]
    th = hnr.xs()
    inside = (t >= t0) & (t <= t1)
    m["f0_in"] = f0[inside] if inside.any() else np.zeros(1)
    m["t_in"] = t[inside] if inside.any() else np.zeros(1)
    voiced = m["f0_in"] > 0
    m["voiced_frac"] = float(voiced.mean())
    vh = np.interp(m["t_in"][voiced], th, hv) if voiced.any() else np.array([])
    m["hnr"] = float(vh.mean()) if len(vh) else float("nan")
    tail_start = t0 + (1 - T["tail_frac"]) * m["dur"]
    tv = m["f0_in"][m["t_in"] >= tail_start]
    m["tail_voiced"] = float((tv > 0).mean()) if len(tv) else 0.0
    return m


def spectrum(x):
    import librosa
    x = np.pad(x, (0, max(0, 1024 - len(x))))  # very short tails
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=256, center=False)) ** 2
    f = np.linspace(0, SR / 2, S.shape[0])
    return f, S.sum(axis=1)


def run_gates(path, sid, with_asr=False):
    y = load(path)
    m = measure(y)
    cls = sound_class(sid)
    out = []
    # 1 length
    lo, hi = T["h_len_s"] if cls == "h" else T["stop_len_s"] if cls in ("stop", "stop_like", "combo") else T["cont_len_s"]
    out.append(g("1 length", lo <= m["dur"] <= hi, round(m["dur"], 3), f"band {lo}-{hi} s"))
    # 2 edges, level, clipping
    out.append(g("2a lead silence", m["t0"] < T["max_lead_s"], round(m["t0"], 3), f"< {T['max_lead_s']} s"))
    end_lvl = float(m["env"][m["i1"]] - m["peak_env"])
    out.append(g("2b ends in decay", end_lvl < T["end_cut_db"], round(end_lvl, 1), f"last active frame re peak, < {T['end_cut_db']} dB"))
    pk = 20 * np.log10(m["peak"] + 1e-9)
    out.append(g("2c peak", pk <= T["max_peak_dbfs"], round(pk, 1), f"<= {T['max_peak_dbfs']} dBFS"))
    out.append(g("2d clipping", m["nclip"] < 3, m["nclip"], "samples at full scale, < 3"))
    a, b = T["rms_dbfs"]
    out.append(g("2e active RMS", a <= m["rms_db"] <= b, round(m["rms_db"], 1), f"{a}..{b} dBFS"))
    # 3 one segment
    e = m["env"][m["i0"]: m["i1"] + 1]
    on = e > m["peak_env"] - T["seg_db_below_peak"]
    gap = int(T["seg_gap_s"] * SR / HOP)
    nseg, run = 0, gap + 1
    for v in on:
        if v:
            nseg += run > gap
            run = 0
        else:
            run += 1
    out.append(g("3 one segment", nseg == 1, nseg, "main segments in the energy envelope"))
    # 4 stops
    if cls in ("stop", "stop_like", "combo"):
        k = 4
        rise = float((m["env"][k:] - m["env"][:-k]).max())
        out.append(g("4a burst present", rise >= T["burst_rise_db"], round(rise, 1), f"max rise in 20 ms >= {T['burst_rise_db']} dB"))
        late = e[int(0.12 * SR / HOP):]
        rel = float((late > m["peak_env"] - T["seg_db_below_peak"]).sum() * HOP / SR / m["dur"])
        out.append(g("4b release short", rel < T["release_max_frac"], round(rel, 2), "loud part after first 120 ms / clip"))
    # 5 voicing
    if sid in VOICED_CONT or cls == "vowel":
        out.append(g("5a voiced", m["voiced_frac"] > T["voiced_min_frac"], round(m["voiced_frac"], 2), f"F0 frames > {T['voiced_min_frac']}"))
        out.append(g("5b HNR", m["hnr"] > T["hnr_min_db"], round(m["hnr"], 1), f"> {T['hnr_min_db']} dB"))
    elif sid in UNVOICED:
        out.append(g("5 unvoiced", m["voiced_frac"] < T["unvoiced_max_frac"], round(m["voiced_frac"], 2), f"F0 frames < {T['unvoiced_max_frac']}"))
    # 6 vowel tail after fricatives
    if sid in FRIC_V or sid in FRIC_UNV:
        n0 = int(len(m["seg"]) * (1 - T["tail_frac"]))
        f, P = spectrum(m["seg"][n0:])
        hf = float(P[f > T["hf_hz"]].sum() / (P.sum() + 1e-12))
        if sid in FRIC_V:
            out.append(g("6a buzz to the end", m["tail_voiced"] > T["voiced_min_frac"], round(m["tail_voiced"], 2), "voiced share of the tail"))
            out.append(g("6b frication in tail", hf >= T["tail_hf_min"], round(hf, 2), f"power above {T['hf_hz']} Hz in the tail >= {T['tail_hf_min']}"))
        else:
            out.append(g("6 no vowel tail", m["tail_voiced"] < T["tail_unvoiced_max"], round(m["tail_voiced"], 2), "voiced share of the tail"))
    # 7 fricative centre of gravity
    if sid in ("cons-s", "digraph-sh"):
        f, P = spectrum(m["seg"])
        cog = float((f * P).sum() / (P.sum() + 1e-12))
        if sid == "cons-s":
            out.append(g("7 CoG (s)", cog >= T["s_cog_min_hz"], round(cog), f">= {T['s_cog_min_hz']} Hz"))
        else:
            a, b = T["sh_cog_hz"]
            out.append(g("7 CoG (sh)", a <= cog <= b, round(cog), f"{a}-{b} Hz"))
    # 8 vowels: needs windows from accepted clips
    if cls == "vowel":
        out.append(g("8 vowel formants", None, None, "not run: windows come from accepted clips (M1)"))
    # 9 h
    if sid == "cons-h":
        import librosa
        fl = float(librosa.feature.spectral_flatness(y=m["seg"], n_fft=1024, hop_length=256).mean())
        out.append(g("9a h unvoiced", m["voiced_frac"] < T["h_voiced_max"], round(m["voiced_frac"], 2), f"< {T['h_voiced_max']}"))
        out.append(g("9b h broadband", fl > T["h_flatness_min"], round(fl, 3), f"spectral flatness > {T['h_flatness_min']}"))
    out.append(asr_letter_name(path, sid) if with_asr else g("10 letter name", None, None, "not run (use --with-asr)"))
    out.append(g("11 phone recogniser", None, None, "not run: needs wav2vec2 espeak model, see asr_phone_recogniser()")
               if not with_asr else asr_phone_recogniser(path, sid))
    out.append(g("12 closeness", None, None, "not run: needs accepted takes (flag only)"))
    return out


_whisper = None
INTERJECTIONS = {"ah", "uh", "um", "mm", "hm", "hmm", "huh", "er", "ugh", "ooh", "aah", "eh"}  # not "real words" for this gate
_lex = None


def _lexicon():
    global _lex
    if _lex is None:
        f = "/usr/share/dict/american-english"
        _lex = {w.strip().lower() for w in open(f)} if os.path.exists(f) else set()
        _lex = {w for w in _lex if len(w) > 1}
    return _lex


def asr_letter_name(path, sid):
    """Gate 10. Whisper base.en on CPU. Letter name heard = fail. Nothing heard = inconclusive (None)."""
    global _whisper
    if sid in NAME_IS_SOUND:
        return g("10 letter name", None, None, "not applicable: the letter name is the target sound")
    try:
        from faster_whisper import WhisperModel
        if _whisper is None:
            _whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
        import librosa
        y16 = librosa.resample(load(path), orig_sr=SR, target_sr=16000)  # array in: avoids av/mp3 decoding
        segs, _ = _whisper.transcribe(y16, language="en", beam_size=1)
        text = " ".join(s.text for s in segs).lower()
    except Exception as ex:  # not installed, no model download, etc.
        return g("10 letter name", None, None, f"not run: {type(ex).__name__}: {str(ex)[:80]}")
    words = re.findall(r"[a-z]+", text)
    if not words:
        return g("10 letter name", None, "", "inconclusive: heard nothing")
    bad = [w for w in words if w in LETTER_NAMES or (w not in INTERJECTIONS and w in _lexicon())]
    return g("10 letter name", not bad, text.strip(), "fail if any word is a letter name or a dictionary word")


def asr_phone_recogniser(path, sid):
    """Gate 11 stub: target IPA in the top 3. Only meaningful if M1 shows top-1 >= 60% on accepted takes."""
    try:
        import torch, transformers  # noqa: F401
    except ImportError:
        return g("11 phone recogniser", None, None, "not run: torch/transformers not installed")
    return g("11 phone recogniser", None, None, "not run: model id facebook/wav2vec2-lv-60-espeak-cv-ft unverified, not wired in v0")


def verdict(results):
    fails = [r["gate"] for r in results if r["passed"] is False]
    return fails


def selftest():
    import tempfile, soundfile as sf
    rng = np.random.default_rng(0)

    def shape(x, dur, lead=0.03, fade_in=0.01, fade_out=0.12, rms_db=-20):
        n = int(dur * SR)
        x = x[:n].copy()
        x *= np.minimum(1, np.arange(n) / (fade_in * SR)) * np.minimum(1, np.arange(n)[::-1] / (fade_out * SR))
        x *= 10 ** (rms_db / 20) / np.sqrt((x ** 2).mean())
        return np.concatenate([np.zeros(int(lead * SR)), x, np.zeros(int(0.03 * SR))]).astype(np.float32)

    def tone(dur):
        tt = np.arange(int(dur * SR)) / SR
        return sum(np.sin(2 * np.pi * 150 * k * tt) / k for k in range(1, 20))

    cases = {
        "fricative": (shape(rng.standard_normal(int(0.7 * SR)), 0.7), "cons-s", []),
        "vowel": (shape(tone(0.7), 0.7), "short-a", []),
        "too_long": (shape(tone(2.0), 2.0), "short-a", ["1 length"]),
        "tone_as_s": (shape(tone(0.7), 0.7), "cons-s", ["5 unvoiced", "6 no vowel tail", "7 CoG (s)"]),
    }
    with tempfile.TemporaryDirectory() as d:
        for name, (x, sid, expect) in cases.items():
            p = os.path.join(d, name + ".wav")
            sf.write(p, x, SR, subtype="PCM_16")
            res = run_gates(p, sid)
            fails = verdict(res)
            ok = set(fails) == set(expect)
            print(("PASS" if ok else "FAIL"), name, sid, "fails:", fails or "none", "" if ok else f"expected {expect}")
            if not ok:
                for r in res:
                    print("   ", r)
                sys.exit(1)
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    else:
        pos = [x for x in a if not x.startswith("--")]
        if len(pos) != 2:
            sys.exit(__doc__)
        for r in run_gates(pos[0], pos[1], with_asr="--with-asr" in a):
            s = {True: "pass", False: "FAIL", None: "n/a "}[r["passed"]]
            print(f"{s}  {r['gate']:<22} {r['value']!s:<10} {r['note']}")
