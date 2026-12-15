"""Round 2 shared helpers: captions, chapter/title -> sound ids, CMUdict word -> sound ids, v6 listener scoring, quality measures.
Runs on spark inside .venv-h (cmudict, librosa, soundfile, torch, transformers, faster-whisper)."""
import os, re, json, glob, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from sidmap import SID, IPA2SID, arpa
SIDS = json.load(open(os.path.expanduser("~/kamal/phonics-model/round2/listener_v6/export/sids.json")))
LET = set("""a ay b be bee c see sea d dee e ee ef eff f g gee h aitch j jay k kay l el ell m em n en o oh p pee q cue queue r are s ess t tea tee u you v vee w x ex y why z zed zee eye i""".split())
NAME_IS_SOUND = {"long-a", "long-e", "long-i", "long-o", "long-oo"}
FUNC = set("""the a an is are as in like for says say said sound sounds letter letters makes make it this that and now okay ok so then here we you your let's lets listen repeat after me
turn my first next again good well done excellent great one two three of to at on with by or be can will today word words starts start begins begin with phoneme phonics try also called look watch hear
sounds' called who what when where how our us up down top bottom time is's it's that's there""".split())
ARPA_FIRST = {"P": "stop-p", "B": "stop-b", "T": "stop-t", "D": "stop-d", "K": "stop-ck", "G": "stop-g", "JH": "stop-j", "CH": "digraph-ch", "W": "cons-w", "Y": "cons-y",
              "F": "cons-f", "S": "cons-s", "SH": "digraph-sh", "TH": "digraph-th-quiet", "V": "cons-v", "Z": "cons-z", "DH": "digraph-th-voiced", "ZH": "digraph-zh", "HH": "cons-h",
              "M": "cons-m", "N": "cons-n", "NG": "digraph-ng", "L": "cons-l", "R": "cons-r", "AE": "short-a", "EH": "short-e", "IH": "short-i", "AA": "short-o", "AH": "short-u",
              "UH": "short-oo", "EY": "long-a", "IY": "long-e", "AY": "long-i", "OW": "long-o", "UW": "long-oo", "AO": "aw-au", "OY": "oi-oy", "AW": "ow-ou", "ER": "r-er"}
_cmu = None
def cmu_pron(word):
    global _cmu
    if _cmu is None:
        import cmudict; _cmu = cmudict.dict()
    p = _cmu.get(re.sub(r"[^a-z']", "", word.lower()))
    return p[0] if p else None
def word_sids(word):
    """sound ids an example word can vouch for: its first sound, plus ng / zh / x anywhere in the word."""
    p = cmu_pron(word)
    if not p: return set()
    ph = [x.rstrip("012") for x in p]; out = set()
    f = ph[0]
    if ph[:2] == ["K", "W"]: out.add("extra-qu")
    elif f == "AA" and len(ph) > 1 and ph[1] == "R": out.add("r-ar")
    elif f == "AO" and len(ph) > 1 and ph[1] == "R": out.add("r-or")
    elif f == "IH" and len(ph) > 1 and ph[1] == "R": out.add("r-ear")
    elif f == "EH" and len(ph) > 1 and ph[1] == "R": out.add("r-air")
    elif f == "AH" and p[0].endswith("0"): out.add("schwa")
    elif f in ARPA_FIRST: out.add(ARPA_FIRST[f])
    if "NG" in ph: out.add("digraph-ng")
    if "ZH" in ph: out.add("digraph-zh")
    if ph[-2:] == ["K", "S"] or ph[-2:] == ["K", "S"]: out.add("extra-x")
    return out
# ---- grapheme / IPA names in titles and chapter headings
GR = {"p": ["stop-p"], "b": ["stop-b"], "t": ["stop-t"], "d": ["stop-d"], "k": ["stop-ck"], "ck": ["stop-ck"], "g": ["stop-g"], "j": ["stop-j"], "ch": ["digraph-ch"],
      "w": ["cons-w"], "wh": ["cons-w"], "y": ["cons-y"], "qu": ["extra-qu"], "kw": ["extra-qu"], "x": ["extra-x"], "ks": ["extra-x"], "f": ["cons-f"], "ff": ["cons-f"], "s": ["cons-s"], "ss": ["cons-s"],
      "sh": ["digraph-sh"], "th": ["digraph-th-quiet", "digraph-th-voiced"], "v": ["cons-v"], "z": ["cons-z"], "zz": ["cons-z"], "zh": ["digraph-zh"], "h": ["cons-h"], "m": ["cons-m"], "n": ["cons-n"],
      "ng": ["digraph-ng"], "l": ["cons-l"], "ll": ["cons-l"], "r": ["cons-r"], "ai": ["long-a"], "ay": ["long-a"], "ee": ["long-e"], "igh": ["long-i"], "oa": ["long-o"], "oi": ["oi-oy"], "oy": ["oi-oy"],
      "ow": ["ow-ou"], "ou": ["ow-ou"], "aw": ["aw-au"], "au": ["aw-au"], "ar": ["r-ar"], "or": ["r-or"], "er": ["r-er"], "ur": ["r-er"], "ir": ["r-er"], "ear": ["r-ear"], "air": ["r-air"],
      "schwa": ["schwa"], "ure": ["r-ure"], "oo": ["long-oo", "short-oo"]}
IPAX = {"p": "stop-p", "b": "stop-b", "t": "stop-t", "d": "stop-d", "k": "stop-ck", "ɡ": "stop-g", "g": "stop-g", "dʒ": "stop-j", "tʃ": "digraph-ch", "w": "cons-w", "j": "cons-y", "f": "cons-f", "s": "cons-s",
        "ʃ": "digraph-sh", "θ": "digraph-th-quiet", "v": "cons-v", "z": "cons-z", "ð": "digraph-th-voiced", "ʒ": "digraph-zh", "h": "cons-h", "m": "cons-m", "n": "cons-n", "ŋ": "digraph-ng", "l": "cons-l",
        "r": "cons-r", "ɹ": "cons-r", "æ": "short-a", "e": "short-e", "ɛ": "short-e", "ɪ": "short-i", "ɒ": "short-o", "ʌ": "short-u", "ʊ": "short-oo", "eɪ": "long-a", "iː": "long-e", "aɪ": "long-i", "əʊ": "long-o",
        "oʊ": "long-o", "uː": "long-oo", "ɔː": "aw-au", "ɔɪ": "oi-oy", "aʊ": "ow-ou", "ɑː": "r-ar", "ɜː": "r-er", "ɪə": "r-ear", "eə": "r-air", "ə": "schwa", "ʊə": "r-ure", "kw": "extra-qu", "ks": "extra-x"}
VOICED_W = re.compile(r"\b(voiced|this|that|feather|then|buzz)\b", re.I); QUIET_W = re.compile(r"\b(unvoiced|voiceless|quiet|thin|thing|think|breath)\b", re.I)
def title_sids(text):
    """sound ids a title / chapter heading names. Returns a set (one id = certain, several = ambiguous, empty = none)."""
    t = text or ""; out = set()
    for m in re.findall(r"/([^/\s]{1,3})/|\[([^\]\s]{1,3})\]", t):
        s = (m[0] or m[1]).strip(); 
        if s in IPAX: out.add(IPAX[s])
    low = t.lower()
    for m in re.finditer(r"\b(?:the\s+)?(?:letter\s+|sound\s+|short\s+|long\s+)?(sh|ch|th|zh|ng|qu|ck|wh|[a-z])\b(?:\s+(?:sound|phoneme)|\s+as\s+in|\s*[:=-]|\s*$)", low):
        g = m.group(1); sc = re.sub(r"\s+", " ", m.group(0))
        if g in ("a", "i") and not re.search(r"short|long|sound", sc): continue
        if g in GR: out.update(GR[g])
    for g in ("sh", "ch", "th", "zh", "ng", "qu", "ee", "ai", "oa", "igh", "oi", "ou", "aw", "ear", "air", "ure", "schwa"):
        if re.search(r"\b" + g + r"\b", low) and g in GR and re.search(r"sound|phoneme|digraph|pronounc|/", low): out.update(GR[g])
    mv = re.search(r"\b(short|long)\s+([aeiou])\b", low)
    if mv: out.add({("short", "a"): "short-a", ("short", "e"): "short-e", ("short", "i"): "short-i", ("short", "o"): "short-o", ("short", "u"): "short-u",
                    ("long", "a"): "long-a", ("long", "e"): "long-e", ("long", "i"): "long-i", ("long", "o"): "long-o", ("long", "u"): "long-oo"}[(mv.group(1), mv.group(2))])
    if len(out) > 1 and out <= {"digraph-th-quiet", "digraph-th-voiced"}:
        if VOICED_W.search(t) and not QUIET_W.search(t): out = {"digraph-th-voiced"}
        elif QUIET_W.search(t) and not VOICED_W.search(t): out = {"digraph-th-quiet"}
    if len(out) > 1 and out <= {"long-oo", "short-oo"}:
        if re.search(r"short|book|look", low): out = {"short-oo"}
        elif re.search(r"long|moon|food", low): out = {"long-oo"}
    return out
def description_chapters(desc):
    ch = []
    for l in (desc or "").splitlines():
        m = re.match(r"^\s*\(?(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\)?\s*[-–—:.)]*\s*(.+?)\s*$", l)
        if m: ch.append([int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3)), m.group(4)])
    return [[a, (ch[i + 1][0] if i + 1 < len(ch) else 1e9), t] for i, (a, t) in enumerate(ch)] if len(ch) >= 3 else []
# ---- captions (json3)
def caption_words(vid, root="r2/raw"):
    """word list [{w,t0,t1}] from YouTube json3 captions: manual 'en' first, else any en* (auto). [] when none."""
    cand = [f"{root}/{vid}.en.json3"] + sorted(glob.glob(f"{root}/{vid}.en-*.json3")); manual = None
    for p in cand:
        if os.path.exists(p):
            try: d = json.load(open(p))
            except Exception: continue
            ws = []
            for ev in d.get("events", []):
                segs = ev.get("segs") or []; t0 = ev.get("tStartMs", 0) / 1000.0; end = t0 + ev.get("dDurationMs", 0) / 1000.0
                for i, s in enumerate(segs):
                    w = (s.get("utf8") or "").strip().lower()
                    if not w or w == "\n": continue
                    a = t0 + s.get("tOffsetMs", 0) / 1000.0
                    b = t0 + segs[i + 1].get("tOffsetMs", 0) / 1000.0 if i + 1 < len(segs) else end
                    for ww in w.split(): ws.append(dict(w=ww, t0=a, t1=max(b, a + 0.05)))
            if ws: return ws
    return []
def clean(w): return re.sub(r"[^a-z0-9']", "", w.lower())
# ---- audio helpers
SR = 22050
def vad_segments(y, bridge=5, drop_db=38):
    HOP = 220; n = len(y) // HOP
    env = 20 * np.log10(np.sqrt((y[: n * HOP].reshape(n, HOP) ** 2).mean(1)) + 1e-9)
    ref = np.percentile(env, 97); floor = np.percentile(env, 8); thr = max(ref - drop_db, floor + 10); on = env > thr
    segs, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j < n and (on[j] or (j + bridge < n and on[j:j + bridge].any())): j += 1
            segs.append([i, j]); i = j
        else: i += 1
    out = []
    for k, (a, b) in enumerate(segs):
        prev = segs[k - 1][1] if k else 0; nxt = segs[k + 1][0] if k + 1 < len(segs) else n
        out.append(dict(t0=a * .01, t1=b * .01, gap_before=(a - prev) * .01, gap_after=(nxt - b) * .01, level_db=float(env[a:b].max() - floor),
                        snr_db=float(env[a:b].max() - (np.median(env[max(0, a - 30):a]) if a > 3 else floor))))
    return out, float(floor)
_v6 = None
def v6():
    global _v6
    if _v6 is None:
        import sys, torch
        p = os.path.expanduser("~/kamal/phonics-model/round2/listener_v6/export"); sys.path.insert(0, p)
        from scorer import load_scorer
        os.environ.setdefault("HF_HOME", os.path.expanduser("~/kamal/phonics-model/hf-cache"))
        m = load_scorer(os.path.join(p, "listener_v6.pt")).cuda().eval(); _v6 = m
    return _v6
def v6_score(x22):
    """v6 big listener on one clip (22.05 kHz float32). Returns dict: p_clean_top (top sound id, prob), p_not_clean, ver (47 verifier probs, p(correct | asked sound))."""
    import torch, librosa
    m = v6(); x = librosa.resample(x22.astype("float32"), orig_sr=SR, target_sr=16000)
    w = torch.from_numpy(x)[None].cuda()
    with torch.no_grad():
        f = m.features(w); lg = m.head(f); lp = torch.log_softmax(lg, -1)[0].exp().cpu().numpy()
        ks = torch.arange(47, device=w.device); ff = f.expand(47, -1); lgg = lg.expand(47, -1)
        ver = torch.stack([torch.sigmoid(v(ff, lgg, ks, m.mu, m.sd)) for v in m.vms]).mean(0).cpu().numpy()
    return dict(top=SIDS[int(lp[:47].argmax())], p_top=float(lp[:47].max()), p_not_clean=float(lp[47]), ver=ver)
def f0_median(y, sr=SR):
    import librosa
    if len(y) < 2048: return 0.0
    f0 = librosa.yin(y.astype("float32"), fmin=70, fmax=500, sr=sr, frame_length=1764)
    rms = librosa.feature.rms(y=y.astype("float32"), frame_length=1764, hop_length=441)[0][: len(f0)]
    ok = rms[: len(f0)] > np.percentile(rms, 60); v = f0[: len(ok)][ok]
    return float(np.median(v)) if len(v) else 0.0
def lufs_copy(x, target=-18.0):
    """loudness-normalised copy at the target integrated loudness (BS.1770, pyloudnorm). Clips under 0.4 s are looped to 0.5 s for the measurement only.
    Peak is held under -1 dBFS (then the loudness may fall short: recorded)."""
    import pyloudnorm as pyln
    meter = pyln.Meter(SR); z = x.astype("float64")
    base = z if len(z) >= int(0.5 * SR) else np.tile(z, int(math.ceil(0.5 * SR / max(len(z), 1))))[: int(0.5 * SR)]
    try: l = meter.integrated_loudness(base)
    except Exception: l = float("-inf")
    if not np.isfinite(l): return x.astype("float32"), None
    g = 10 ** ((target - l) / 20); y = z * g; pk = np.abs(y).max()
    if pk > 0.89: y = y * (0.89 / pk)  # -1 dBFS
    try: l2 = meter.integrated_loudness(np.tile(y, int(math.ceil(0.5 * SR / len(y))))[: max(len(y), int(0.5 * SR))])
    except Exception: l2 = None
    return y.astype("float32"), (round(l2, 1) if l2 is not None and np.isfinite(l2) else None)
