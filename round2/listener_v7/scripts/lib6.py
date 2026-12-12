"""listener v6 shared helpers: registry, speaker-disjoint splits, artefact + added-vowel negatives."""
import os, sys, json, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.dirname(HERE); V6 = os.path.join(os.path.dirname(V7), "listener_v6")
KM = os.path.expanduser("~/kamal/phonics-model"); R2 = os.path.join(KM, "round2"); V4S = os.path.join(R2, "listener_v4", "scripts")
sys.path.insert(0, V4S); sys.path.insert(0, HERE)
from v4lib import SIDS, S2I, NEG, SR
from data import prep, load16
LETTER2SID = dict(a="short-a", b="stop-b", c="stop-ck", d="stop-d", e="short-e", f="cons-f", g="stop-g", h="cons-h", i="short-i", j="stop-j", k="stop-ck", l="cons-l", m="cons-m",
                  n="cons-n", o="short-o", p="stop-p", q="extra-qu", r="cons-r", s="cons-s", t="stop-t", u="short-u", v="cons-v", w="cons-w", x="extra-x", y="cons-y", z="cons-z")
HIL = dict(ae="short-a", ah="short-o", aw="aw-au", eh="short-e", er="r-er", ei="long-a", ih="short-i", iy="long-e", oa="long-o", oo="short-oo", uh="short-u", uw="long-oo")
CONSONANT = {s for s in SIDS if s.startswith(("stop", "cons", "digraph", "extra"))}
VOWEL_TAIL_KEYS = ["uh", "ah", "er", "ih", "eh"]
# splits (speaker level). TEST: T1c speakers + hillenbrand test speakers. VAL: web small speakers + hillenbrand val speakers + real letter names (alpha). Everything else TRAIN.
TEST_WEB = {"wh_r001", "wh_j001"}
VAL_WEB = {"wh_g001", "wh_n001", "wh_n002", "wh_w001", "wh_w002", "wh_w003", "wh_w004", "wh_w005"}
NEG_ONLY = {"wh_g002"}            # SoundScript: letter-name-like, used ONLY as a negative test set
R2ARM = {"wh_w101", "wh_w102", "wh_w103", "wh_w104", "wh_w105", "wh_w106"}   # webharvest round 2, not ear-approved: separate training arm
def hil_split(spk, order):   # order = index of the speaker inside its group (sorted)
    return "test" if order % 5 == 0 else ("val" if order % 10 == 3 else "train")
def rms(x): return float(np.sqrt(np.mean(x ** 2)) + 1e-9)
def fade6(x, n=160):
    x = x.copy(); n = min(n, len(x) // 2)
    if n > 1: x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
    return x
def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n)); f = np.arange(len(X)); f[0] = 1; y = np.fft.irfft(X / np.sqrt(f), n); return (y / (np.std(y) + 1e-9)).astype(np.float32)
# ---- artefacts (all return a wave; caller labels it 'not a clean sound')
def a_clip(x, rng): x = x / (np.abs(x).max() + 1e-9); return np.clip(x * rng.uniform(5, 30), -1, 1)
def a_hum(x, rng):
    f = rng.choice([50., 60.]); t = np.arange(len(x)) / SR; h = sum(np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6.28)) / k for k in (1, 2, 3, 4, 5))
    return x + h * rms(x) / rms(h) * 10 ** (-rng.uniform(-8, 6) / 20)
def a_noise(x, rng):
    n = pink(len(x), rng) if rng.random() < 0.6 else rng.standard_normal(len(x)).astype(np.float32)
    return x + n * rms(x) * 10 ** (-rng.uniform(-10, 4) / 20)
def a_buzz(x, rng):   # vocoder-like: zero-phase STFT (robot voice) or ring modulation
    if rng.random() < 0.5:
        import scipy.signal as ss
        _, _, Z = ss.stft(x, SR, nperseg=512, noverlap=384); _, y = ss.istft(np.abs(Z), SR, nperseg=512, noverlap=384); return y.astype(np.float32)
    t = np.arange(len(x)) / SR; return x * (0.4 + 0.6 * np.sign(np.sin(2 * np.pi * rng.uniform(70, 250) * t)))
def a_lowbit(x, rng):
    import scipy.signal as ss
    y = ss.resample_poly(ss.resample_poly(x, 1, 4), 4, 1)[:len(x)]; q = 2 ** rng.integers(3, 6); return np.round(y / (np.abs(y).max() + 1e-9) * q) / q
def a_dropout(x, rng):
    x = x.copy()
    for _ in range(int(rng.integers(2, 5))):
        n = int(rng.uniform(.025, .07) * SR)
        if len(x) > n: s = int(rng.integers(0, len(x) - n)); x[s:s + n] = 0
    return x
def a_reverb(x, rng):
    L = int(rng.uniform(.6, 1.6) * SR); ir = rng.standard_normal(L) * np.exp(-np.arange(L) / SR * 6.9 / rng.uniform(.6, 1.6)); ir[0] = 1
    import scipy.signal as ss
    return ss.fftconvolve(x, ir * 0.35)[:len(x) + SR // 2]
def a_trunc(x, rng): return x[:max(800, int(len(x) * rng.uniform(.25, .55)))]
ARTS = dict(clip=a_clip, hum=a_hum, noise=a_noise, buzz=a_buzz, lowbit=a_lowbit, dropout=a_dropout, reverb=a_reverb, trunc=a_trunc)
def artefact(x, kind, rng): return np.asarray(ARTS[kind](np.asarray(x, np.float32), rng), np.float32)
def added_vowel(cons, vow, rng):
    """'buh': consonant clip + a short vowel tail, crossfaded."""
    c = np.asarray(cons, np.float32); v = np.asarray(vow, np.float32)
    c = c / (np.abs(c).max() + 1e-9); v = v[:int(rng.uniform(.12, .32) * SR)]; v = fade6(v / (rms(v)) * rms(c) * rng.uniform(.5, 1.3), 400)
    gap = np.zeros(int(rng.uniform(0, .02) * SR), np.float32); xf = min(240, len(c) // 4)
    out = np.concatenate([c, gap, v]);
    if len(gap) == 0 and xf > 8: out = np.concatenate([c[:-xf], c[-xf:] * np.linspace(1, 0, xf) + v[:xf] * np.linspace(0, 1, xf), v[xf:]]) if len(v) > xf else out
    return out.astype(np.float32)
def two_sounds(a, b, rng): return np.concatenate([a, np.zeros(int(rng.uniform(.05, .2) * SR), np.float32), b * (rms(a) / rms(b))]).astype(np.float32)
