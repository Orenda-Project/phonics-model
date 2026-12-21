"""Gauntlet S (res/cutout) stage 3: find every instance of each target sound in p228's aligned speech, cut it, lengthen held sounds, write candidates.
usage (.venv-h -I): cutout_cut.py [TOPK=40] [ONLY=sid,sid] [TAG=r1]  -> res/cutout/cand_<TAG>/<sid>/<id>.wav + res/cutout/work/cands_<TAG>.jsonl
Knobs by env: PITCH=keep|soft, TSCALE=1.0 (multiplies the target length), FMAX=2.0 (max PSOLA factor; 1 = natural length, no processing), UMAX=3 (max forward/backward tiling of real hiss), TFIX=0.3 (one target length for every held sound: lengthen only as far as needed to reach it), BAN=file with one 'utt:k' per line."""
import os, sys, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cutout_lib import *
import soundfile as sf, librosa, parselmouth
from scipy.signal import stft
TOPK = int(sys.argv[1]) if len(sys.argv) > 1 else 40; ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] != "all" else None; TAG = sys.argv[3] if len(sys.argv) > 3 else "r1"
PITCH = os.environ.get("PITCH", "keep"); TSCALE = float(os.environ.get("TSCALE", "1")); FMAX = float(os.environ.get("FMAX", "2.0"))
UMAX = float(os.environ.get("UMAX", "3")); BAN = set(open(os.environ["BAN"]).read().split()) if os.environ.get("BAN") else set()
AW = re.compile(r"(aw|au|ough|all|alk|alt|alc|ald|alw|alm|^al)"); RR = re.compile(r"(or|oar|oor|our|ore|ar)")
HOP = 110; tc = lambda i: i * 0.02 + 0.0125
def db(x): return 20 * np.log10(np.maximum(x, 1e-9))
phones = {json.loads(l)["utt"]: json.loads(l) for l in open(C + "/work/phones.jsonl")}
raw = collections.defaultdict(list); stat = collections.Counter(); AUD = {}
for l in open(C + "/work/align.jsonl"):
    al = json.loads(l); pr = phones[al["utt"]]; y, sr = sf.read(f"{C}/src/{al['utt']}.wav", dtype="float32"); N = len(y); dur = N / SR; AUD[al["utt"]] = y
    e = db(librosa.feature.rms(y=y, frame_length=441, hop_length=HOP)[0]); floor = np.percentile(e, 5); peak = np.percentile(e, 99); low = e < min(max(floor + 12, peak - 50), peak - 30)
    def runs(minfr):
        m = np.zeros(len(low), bool); i = 0
        while i < len(low):
            if low[i]:
                j = i
                while j < len(low) and low[j]: j += 1
                if j - i >= minfr: m[i:j] = True
                i = j
            else: i += 1
        return m
    gap = runs(8); pause = runs(30)      # 40 ms low energy = gap (stop closures too); 150 ms = a real pause
    fi = lambda t: int(min(max(t * SR / HOP, 0), len(low) - 1))
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=512, hop_length=HOP)[1:]; ch = np.zeros(mf.shape[1]); ch[2:-2] = np.linalg.norm(mf[:, 4:] - mf[:, :-4], axis=0)
    pt = parselmouth.Sound(y.astype(np.float64), SR).to_pitch_ac(time_step=0.005, pitch_floor=100, pitch_ceiling=500, voicing_threshold=0.5); f0 = pt.selected_array["frequency"]; vt = pt.xs()
    def vfrac(t0, t1):
        m = (vt >= t0) & (vt <= t1); return float((f0[m] > 0).mean()) if m.any() else 0.0
    W = pr["words"]; U = []; k = 0; A = al["units"]
    while k < len(A):     # merge i+ə / ʊ+ə into the centring diphthongs
        u = dict(A[k]); n2 = A[k + 1] if k + 1 < len(A) else None; sym = W[u["wi"]]["units"][u["ui"]]["u"]; u["sym"] = sym; u["ulast"] = u["ui"]; u["st"] = W[u["wi"]]["units"][u["ui"]]["st"]
        if n2 and n2["wi"] == u["wi"] and n2["ui"] == u["ui"] + 1 and sym in ("i", "ʊ") and W[n2["wi"]]["units"][n2["ui"]]["u"] == "ə":
            wd = W[u["wi"]]["w"]
            if (sym == "i" and re.search(r"(ear|eer|ere|ier|eir)", wd)) or (sym == "ʊ" and re.search(r"(ure|our|oor)", wd)):
                u["b"] = n2["b"]; u["conf"] = min(u["conf"], n2["conf"]); u["sym"] = "ɪə" if sym == "i" else "ʊə"; u["ulast"] = n2["ui"]; k += 1
        U.append(u); k += 1
    # boundaries: biggest spectral change between two neighbouring CTC spikes; gaps (closures, pauses) split the pair
    for k, u in enumerate(U):
        u["ta"], u["tb"] = tc(u["a"]), tc(u["b"]); u["left"] = max(u["ta"] - 0.08, 0); u["right"] = min(u["tb"] + 0.08, dur); u["pre_pause"] = u["post_pause"] = False; u["gapL"] = u["gapR"] = False
    for k in range(len(U) + 1):
        p = U[k - 1] if k else None; u = U[k] if k < len(U) else None
        lo = p["tb"] if p else max(0, u["ta"] - 0.4); hi = u["ta"] if u else min(dur, p["tb"] + 0.5); a, b = fi(lo), fi(hi)
        g = np.where(gap[a:b + 1])[0]
        if len(g):
            gs, ge = (a + g[0]) * HOP / SR, (a + g[-1] + 1) * HOP / SR; real = bool(pause[a + g[0]:a + g[-1] + 1].any()) or p is None or u is None
            if p: p["right"] = max(gs, p["tb"]); p["gapR"] = True; p["pre_pause"] = real
            if u: u["left"] = min(ge, u["ta"]); u["gapL"] = True; u["post_pause"] = real
        elif p and u:
            bd = (a + int(ch[a:b + 1].argmax())) * HOP / SR if b - a >= 3 else (lo + hi) / 2; p["right"] = u["left"] = bd
    for k, u in enumerate(U):
        w = W[u["wi"]]; word = w["w"]; sym = u["sym"]; p = U[k - 1] if k else None; n = U[k + 1] if k + 1 < len(U) else None
        first = u["ui"] == 0; last = u["ulast"] == len(w["units"]) - 1; key = f"{al['utt']}:{k}"
        if key in BAN: continue
        base = dict(utt=al["utt"], k=k, word=word, sym=sym, prev=p["sym"] if p else "", next=n["sym"] if n else "", conf=round(u["conf"], 3), st=u["st"], first=first, last=last,
                    pre_pause=bool(u["pre_pause"] and last), post_pause=bool(u["post_pause"] and first), left=round(u["left"], 4), right=round(u["right"], 4), floor=float(floor), peak=float(peak))
        def burst_of(uu):
            w0, w1 = int(max(uu["left"] - 0.03, 0) * SR), int(min(uu["tb"] + 0.07, dur) * SR); seg = y[w0:w1]
            if len(seg) < 600: return None
            f, t, Z = stft(seg, SR, nperseg=88, noverlap=66); hf = db(np.sqrt((np.abs(Z[f > 1500]) ** 2).sum(0) + 1e-12))
            if len(hf) < 6: return None
            rise = hf[2:] - hf[:-2]; j = int(rise.argmax())
            if rise[j] < 9: return None
            return float(t[j + 1] + w0 / SR)
        def voice_on(t, lim):
            for kk in range(int(np.searchsorted(vt, t + 0.004)), len(vt)):
                if vt[kk] > lim: return None
                if f0[kk] > 0 and f0[min(kk + 2, len(f0) - 1)] > 0: return float(vt[kk])
            return None
        # ---- clusters cut whole from real words: x = /ks/, qu = /kw/
        if sym == "k" and n and n["wi"] == u["wi"] and n["sym"] in ("s", "w"):
            b0 = burst_of(u)
            if b0 is not None:
                r2 = dict(base, sid="extra-x" if n["sym"] == "s" else "extra-qu", kind="cluster", burst=b0, mid=round(n["left"], 4), right=round(n["right"], 4), nlast=n["ulast"] == len(w["units"]) - 1, npre=bool(n["pre_pause"]), word=word)
                raw[r2["sid"]].append(r2)
        if sym not in SOUND_MAP: continue
        sid = SOUND_MAP[sym]
        if sid == "@or_aw":
            sid = "aw-au" if AW.search(word) else ("r-or" if RR.search(word) else None)
            if sid is None: continue
        if ONLY and sid not in ONLY and not (ONLY & {"extra-x", "extra-qu"}): continue
        span = u["right"] - u["left"]
        if sid in STOPS:
            b0 = burst_of(u)
            if b0 is None: stat["no_burst"] += 1; continue
            nv = bool(n and n["wi"] == u["wi"] and n["sym"][0] in VSYM); aff = sid in ("stop-j", "digraph-ch")
            if base["pre_pause"]:
                ge = None
                for kk in range(fi(b0 + 0.02), min(len(low), fi(b0 + 0.4))):
                    if pause[kk] or (low[kk] and kk > fi(b0 + 0.05)): ge = kk * HOP / SR; break
                end = min(b0 + (0.22 if aff else 0.16), ge + 0.01 if ge else dur, dur); lab = "final"
            elif nv and not (p and p["wi"] == u["wi"] and p["sym"] == "s"):
                vo = voice_on(b0, b0 + 0.2); mx = b0 + (0.2 if aff else 0.12)
                if sid in STOPV or aff: end = min(mx, vo - 0.004 if vo else mx, n["ta"] - 0.005)
                else: end = min(b0 + 0.03, (vo + 0.012) if vo else b0 + 0.03)      # voiced stop: burst and at most one or two pitch periods, never the vowel
                lab = "onset"
            else: stat["stop_ctx"] += 1; continue
            lead = 0.012
            if sid not in STOPV and vfrac(b0 - 0.06, b0 - 0.005) > 0.6 and not aff: lead = 0.06; lab += "+voicebar"
            cs = max(0, b0 - lead); 
            if end - cs < 0.03: stat["stop_short"] += 1; continue
            raw[sid].append(dict(base, sid=sid, kind="stop", lab=lab, cs=round(cs, 4), ce=round(end, 4), burst=round(b0, 4), vf=round(vfrac(b0, end), 2), rms=float(db(np.sqrt(np.mean(y[int(cs * SR):int(end * SR)] ** 2))))))
            continue
        # ---- held sounds
        if span < 0.05: stat[f"span_{sid}"] += 1; continue
        L, Rr = u["left"], u["right"]
        if sid in DIPH: cs, ce = L + (0.0 if base["post_pause"] else 0.012), Rr - (0.0 if base["pre_pause"] else 0.012)
        elif sid in GLIDE: cs, ce = L + 0.004, L + 0.6 * span
        elif sid in ("cons-l", "cons-r"): cs, ce = L + 0.1 * span, Rr - 0.25 * span
        else: cs, ce = L + (0.05 if base["post_pause"] else max(0.2 * span, 0.012)), Rr - (0.0 if base["pre_pause"] else max(0.2 * span, 0.012))
        if base["pre_pause"] and sid not in GLIDE:      # natural decay into the pause: stop where the level has fallen 18 dB under the core
            a, b = fi(cs), fi(ce); med = np.median(e[a:b + 1]) if b > a else e[a]
            while b > a + 4 and e[b] < med - 18: b -= 1
            ce = min(ce, (b + 1) * HOP / SR)
        if sid not in DIPH and sid not in GLIDE and fi(ce) - fi(cs) >= 6:
            # keep only the run of frames that sound like the middle of the phone (drops glides into the neighbours and wrong boundaries)
            a, b = fi(cs), fi(ce); c0, c1 = a + (b - a) // 3, b - (b - a) // 3; medv = np.median(mf[:, c0:c1 + 1], 1, keepdims=True); dist = np.linalg.norm(mf - medv, axis=0)
            thr = 2.0 * np.median(dist[c0:c1 + 1]) + 4; lo, hi = c0, c1; A0, B0 = fi(u["left"]), fi(u["right"])
            while lo > A0 and dist[lo - 1] < thr: lo -= 1
            while hi < B0 and dist[hi + 1] < thr and not low[hi + 1]: hi += 1
            cs, ce = max(lo * HOP / SR, u["left"]), min((hi + 1) * HOP / SR, u["right"])
        if ce - cs < 0.035: stat[f"core_{sid}"] += 1; continue
        a, b = fi(cs), fi(ce); vf = vfrac(cs, ce); core = mf[:, a:b + 1]; steady = float(np.linalg.norm(core - np.median(core, 1, keepdims=True), axis=0).mean()) if core.shape[1] > 2 else 99.0
        seg = y[int(cs * SR):int(ce * SR)]; rms = float(db(np.sqrt(np.mean(seg ** 2)))); f, t, Z = stft(seg, SR, nperseg=min(512, len(seg))); mag = np.abs(Z).mean(1); cent = float((f * mag).sum() / (mag.sum() + 1e-9))
        weak = sid in ("cons-f", "digraph-th-quiet", "cons-h", "cons-v", "digraph-th-voiced", "digraph-zh", "cons-z")
        ok = rms > floor + (8 if weak else 18) and np.mean(np.abs(seg) > 0.985) < 0.001
        if not ok: stat[f"lvl_{sid}"] += 1
        if sid in UNV: ok2 = vf <= 0.4
        elif sid in VFRIC: ok2 = vf >= 0.3
        else: ok2 = vf >= 0.85
        if not ok2: stat[f"vf_{sid}"] += 1
        ok = ok and ok2
        if sid == "cons-s": ok = ok and cent > 4500
        if sid == "digraph-sh": ok = ok and 2200 < cent < 5800
        if not ok: stat["check_fail"] += 1; continue
        raw[sid].append(dict(base, sid=sid, kind="hold", cs=round(cs, 4), ce=round(ce, 4), vf=round(vf, 2), steady=round(steady, 2), rms=round(rms, 1), cent=round(cent)))
print({s: len(raw[s]) for s in ALL}, dict(stat), flush=True)
def prior(r):
    sid = r["sid"]; d = r["ce"] - r["cs"] if "ce" in r else 0; nx, pv = r["next"][:1], r["prev"][:1]; s = 0.0
    if r["kind"] == "stop":
        s += 2.0 * (r["lab"].startswith("final")) + (1.0 if "voicebar" in r["lab"] else 0) + min(d, 0.12) * 10 + r["conf"] + (r["rms"] - r["peak"]) / 20 + (0.5 if r["st"] or nx in VSYM else 0)
        return s
    if r["kind"] == "cluster": return (2.0 if r["npre"] else 0) + r["conf"] + (r["right"] - r["mid"]) * 5
    s += min(d, 0.35) * 30 + r["conf"] - r["steady"] / 40 * (0 if sid in DIPH else 1) + (r["rms"] - r["peak"]) / 15
    if sid in VOWELS:
        s += 1.0 * (r["st"] == 1) + 1.5 * r["pre_pause"]
        if pv in "mnŋ" or nx in "mnŋ": s -= 1.5       # nasalised vowels
        if pv in "wjɹl" and pv: s -= 0.7
        if nx in "ɹl" and nx: s -= 1.0
        if sid == "schwa" and r["sym"] == "ɐ" and r["last"]: s += 1.0
    else:
        if sid in ("cons-l", "cons-r", "cons-h") or sid in GLIDE:
            s += 1.0 * (nx in VSYM and nx != "") + 0.7 * r["first"] + 0.7 * r["post_pause"]
            if sid == "cons-l" and not (nx and nx in VSYM): s -= 2.0      # dark l sounds like a vowel
        else: s += 1.2 * r["pre_pause"] + 0.6 * r["post_pause"]
        if sid in SON and (pv in "mnŋ" or nx in "mnŋ"): s -= 0.5
    return s
def make(r):
    y = AUD[r["utt"]]; sid = r["sid"]; g = lambda t: int(round(t * SR))
    if r["kind"] == "stop":
        seg = y[g(r["cs"]):g(r["ce"])]; out = fade(seg, 4 if "voicebar" not in r["lab"] else 15, 12 if r["lab"].startswith("onset") else 25); r["F"] = 1.0; return out
    if r["kind"] == "cluster":
        kpart = y[g(r["burst"] - 0.012):g(r["mid"] + 0.012)]
        if sid == "extra-x":
            sp = y[g(r["mid"] + 0.004):g(r["right"] - (0 if r["npre"] else 0.012))]; T = 0.3 * TSCALE; F = float(np.clip(T / (len(sp) / SR), 1, UMAX)); r["F"] = round(F, 2)
            return fade(xfade(kpart, tile(sp, F) if F > 1.05 else sp, 8), 4, 70)
        a, b = g(r["mid"] + 0.004), g(r["mid"] + 0.6 * (r["right"] - r["mid"])); ld = min(a, g(0.05)); tr = min(len(y) - b, g(0.05)); T = 0.28 * TSCALE; F = float(np.clip(T / ((b - a) / SR), 1, FMAX)); r["F"] = round(F, 2)
        return fade(xfade(kpart, pstretch(y[a - ld:b + tr], F, PITCH, (ld, tr)), 8), 4, 60)
    a, b = g(r["cs"]), g(r["ce"]); T = float(os.environ["TFIX"]) if os.environ.get("TFIX") else TARGET[sid] * TSCALE; F = max(1.0, T / ((b - a) / SR))
    if sid in UNV:
        F = min(F, UMAX); out = tile(y[a:b], F) if F > 1.05 else y[a:b].copy(); fi_, fo_ = 45, 110
    else:
        F = min(F, FMAX); ld = min(a, g(0.05)); tr = min(len(y) - b, g(0.05)); out = pstretch(y[a - ld:b + tr], F, PITCH, (ld, tr)) if F > 1.05 else y[a:b].copy(); fi_, fo_ = (25, 110) if sid not in VFRIC else (40, 110)
        if sid in GLIDE: fi_, fo_ = 30, 80
    r["F"] = round(float(F), 2); return fade(out, fi_, fo_)
fo = open(f"{C}/work/cands_{TAG}.jsonl", "w"); n = 0
for sid in ALL:
    if ONLY and sid not in ONLY: continue
    L = sorted(raw[sid], key=prior, reverse=True)[:TOPK]; os.makedirs(f"{C}/cand_{TAG}/{sid}", exist_ok=True)
    for i, r in enumerate(L):
        try: out = make(r)
        except Exception as ex: stat["make_fail"] += 1; print("fail", sid, r["utt"], repr(ex)[:120]); continue
        if len(out) < 300 or not np.isfinite(out).all(): continue
        r["id"] = f"{sid}__{r['utt']}_{r['k']:03d}_{TAG}"; r["prior"] = round(prior(r), 2); r["rank"] = i; r["dur"] = round(len(out) / SR, 3); r["pitch"] = PITCH; r["tag"] = TAG
        sf.write(f"{C}/cand_{TAG}/{sid}/{r['id']}.wav", pad(norm(out)), SR, subtype="PCM_16"); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
print("cands", n, dict(stat))
