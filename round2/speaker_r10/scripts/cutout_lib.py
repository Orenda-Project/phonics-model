"""Gauntlet S (res/cutout): build each of the 47 sounds from real p228 speech (VCTK 0.92, CC BY 4.0). Shared DSP.
Voiced holds = Praat PSOLA (overlap-add) lengthening; unvoiced hiss = random-phase spectral lengthening; stops = burst + aspiration, untouched."""
import os, numpy as np
SR = 22050
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"; C = f"{S}/res/cutout"; LIVE = f"{S}/res/bake/Yg9_250fix_p228"
SOUND_MAP = {"æ": "short-a", "ɛ": "short-e", "ɪ": "short-i", "ɒ": "short-o", "ʌ": "short-u", "ʊ": "short-oo", "eɪ": "long-a", "iː": "long-e", "aɪ": "long-i", "əʊ": "long-o", "uː": "long-oo",
 "ɔː": "@or_aw", "ɔɪ": "oi-oy", "aʊ": "ow-ou", "ɑː": "r-ar", "ɜː": "r-er", "ɪə": "r-ear", "iə": "r-ear", "eə": "r-air", "ʊə": "r-ure", "ə": "schwa", "ɐ": "schwa",
 "p": "stop-p", "b": "stop-b", "t": "stop-t", "d": "stop-d", "k": "stop-ck", "ɡ": "stop-g", "dʒ": "stop-j", "tʃ": "digraph-ch",
 "w": "cons-w", "j": "cons-y", "f": "cons-f", "s": "cons-s", "ʃ": "digraph-sh", "θ": "digraph-th-quiet", "v": "cons-v", "z": "cons-z", "ð": "digraph-th-voiced", "ʒ": "digraph-zh",
 "h": "cons-h", "m": "cons-m", "n": "cons-n", "ŋ": "digraph-ng", "l": "cons-l", "ɹ": "cons-r"}
UNV = {"cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h"}; VFRIC = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}
STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}; STOPV = {"stop-p", "stop-ck", "stop-t", "digraph-ch"}
SHORTV = {"short-a", "short-e", "short-i", "short-o", "short-u", "short-oo", "schwa"}; LONGV = {"long-e", "long-oo", "aw-au", "r-ar", "r-or", "r-er"}
DIPH = {"long-a", "long-i", "long-o", "oi-oy", "ow-ou", "r-ear", "r-air", "r-ure"}; VOWELS = SHORTV | LONGV | DIPH
GLIDE = {"cons-w", "cons-y"}; SON = {"cons-m", "cons-n", "digraph-ng", "cons-l", "cons-r"}
VSYM = set("aeiouɑɐəɛɪʊʌɔæɒɜ")
TARGET = {**{s: 0.55 for s in SON | UNV | VFRIC}, **{s: 0.5 for s in SHORTV | GLIDE}, **{s: 0.6 for s in LONGV | DIPH}, "cons-h": 0.4, "schwa": 0.45}
ALL = ["stop-p","stop-b","stop-t","stop-d","stop-ck","stop-g","stop-j","digraph-ch","cons-w","cons-y","extra-qu","extra-x","cons-f","cons-s","digraph-sh","digraph-th-quiet","cons-v","cons-z",
       "digraph-th-voiced","digraph-zh","cons-h","cons-m","cons-n","digraph-ng","cons-l","cons-r","short-a","short-e","short-i","short-o","short-u","short-oo","long-a","long-e","long-i","long-o",
       "long-oo","aw-au","oi-oy","ow-ou","r-ar","r-or","r-er","r-ear","r-air","schwa","r-ure"]
def fade(y, a_ms, b_ms):
    y = y.copy(); a = min(int(SR * a_ms / 1000), len(y) // 2); b = min(int(SR * b_ms / 1000), len(y) // 2)
    if a: y[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if b: y[len(y) - b:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(b) / b)
    return y
def xfade(a, b, ms=8):
    n = min(int(SR * ms / 1000), len(a), len(b)); w = np.linspace(0, 1, n)
    return np.concatenate([a[:len(a) - n], a[len(a) - n:] * (1 - w) + b[:n] * w, b[n:]])
def nstretch(seg, F, seed=0):
    """unvoiced lengthening: time-interpolated magnitude spectrogram with fresh random phases (noise stays noise, no repeated grains)."""
    import librosa
    n_fft, hop = 512, 64; rng = np.random.default_rng(seed)
    pad = np.concatenate([seg[n_fft // 2:0:-1], seg, seg[-2:-n_fft // 2 - 2:-1]]) if len(seg) > n_fft else seg
    M = np.abs(librosa.stft(pad, n_fft=n_fft, hop_length=hop, center=True)); n = M.shape[1]; m = max(2, int(round(n * F)))
    x = np.linspace(0, n - 1, m); i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, n - 1); w = x - i0
    Mi = M[:, i0] * (1 - w) + M[:, i1] * w; out = librosa.istft(Mi * np.exp(2j * np.pi * rng.random(Mi.shape)), hop_length=hop, n_fft=n_fft)
    k = int(n_fft // 2 * 1.0); out = out[k:len(out) - k] if len(out) > 4 * k else out
    return (out * (np.sqrt(np.mean(seg ** 2)) / (np.sqrt(np.mean(out ** 2)) + 1e-9))).astype("float32")
def tile(seg, F, ms=15):
    """unvoiced lengthening with NO resynthesis: the real hiss played forward, then backward, then forward ..., joined with equal-power crossfades (time domain only)."""
    n = int(SR * ms / 1000); m = int(len(seg) * F)
    if len(seg) < 4 * n: return seg
    out = seg.copy(); k = 1; w = np.sin(0.5 * np.pi * np.arange(n) / n)
    while len(out) < m:
        nx = seg[::-1] if k % 2 else seg; out = np.concatenate([out[:-n], out[-n:] * w[::-1] + nx[:n] * w, nx[n:]]); k += 1
    return out[:m].astype("float32")
def pstretch(seg, F, pitch="soft", ctx=None):
    """voiced lengthening with Praat PSOLA. seg may carry context (ctx = (lead_samples, trail_samples)) so pitch marks at the edges are good; the context is cut off after resynthesis.
    pitch: 'keep' = original contour slowed down; 'soft' = excursions halved around the median and a gentle 1.5 semitone fall (a held teaching sound, not a word fragment)."""
    import parselmouth
    from parselmouth.praat import call
    lead, trail = ctx or (0, 0); snd = parselmouth.Sound(seg.astype(np.float64), SR); dur = snd.duration; t0 = lead / SR; t1 = dur - trail / SR
    man = call(snd, "To Manipulation", 0.005, 100, 500)
    if pitch.startswith("flat:"):
        new = call("Create PitchTier", "p", 0, dur); call(new, "Add point", dur / 2, float(pitch[5:])); call([new, man], "Replace pitch tier")
    if pitch == "soft":
        pt = call(man, "Extract pitch tier"); n = int(call(pt, "Get number of points"))
        if n >= 2:
            ts = [call(pt, "Get time from index", i + 1) for i in range(n)]; fs = np.array([call(pt, "Get value at index", i + 1) for i in range(n)])
            inside = [f for t, f in zip(ts, fs) if t0 <= t <= t1] or list(fs); med = float(np.median(inside)); new = call("Create PitchTier", "p", 0, dur)
            for t, f in zip(ts, fs):
                f = float(np.clip(f, med * 0.8, med * 1.25)); x = min(max((t - t0) / max(t1 - t0, 1e-3), 0), 1)
                call(new, "Add point", t, med * (f / med) ** 0.5 * 2 ** (-(1.5 / 12) * (x - 0.5)))
            call([new, man], "Replace pitch tier")
    dt = call("Create DurationTier", "d", 0, dur); e = 0.001
    if t0 > 2 * e: call(dt, "Add point", 0, 1); call(dt, "Add point", t0 - e, 1)
    call(dt, "Add point", t0, F); call(dt, "Add point", t1, F)
    if dur - t1 > 2 * e: call(dt, "Add point", t1 + e, 1); call(dt, "Add point", dur, 1)
    call([dt, man], "Replace duration tier"); out = call(man, "Get resynthesis (overlap-add)").values[0].astype("float32")
    a = lead; b = a + int(round((t1 - t0) * F * SR)); return out[a:min(b, len(out))]
def norm(y, peak=0.9): return (y / (np.abs(y).max() + 1e-9) * peak).astype("float32")
def pad(y, lead=0.02, tail=0.04): return np.concatenate([np.zeros(int(SR * lead), "float32"), y.astype("float32"), np.zeros(int(SR * tail), "float32")])
