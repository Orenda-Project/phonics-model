"""Stage 3: from alignments, find candidate cuts for the 47 sounds, apply machine checks, write float wavs + candidates.jsonl.
usage: cut.py PHONES.jsonl ALIGN.jsonl OUTDIR [SHARD/NSHARDS]     (venv-h, CPU, nice)
Mapping table lives in SOUND_MAP below (also written to REPORT.md)."""
import os, sys, re, json, collections
import numpy as np, soundfile as sf, parselmouth
from scipy.signal import stft
KM = os.path.expanduser("~/kamal/phonics-model"); WAV = KM + "/round2/speaker_r10/data/mix/wavs"
SR = 22050
# espeak en-gb-x-rp unit -> sound id. kind: c = continuant/vowel, s = stop/affricate
SOUND_MAP = {
 "æ": ("short-a", "c"), "ɛ": ("short-e", "c"), "ɪ": ("short-i", "c"), "ɒ": ("short-o", "c"), "ʌ": ("short-u", "c"), "ʊ": ("short-oo", "c"),
 "eɪ": ("long-a", "c"), "iː": ("long-e", "c"), "aɪ": ("long-i", "c"), "əʊ": ("long-o", "c"), "uː": ("long-oo", "c"),
 "ɔː": ("@or_aw", "c"), "ɔɪ": ("oi-oy", "c"), "aʊ": ("ow-ou", "c"), "ɑː": ("r-ar", "c"), "ɜː": ("r-er", "c"), "ɪə": ("r-ear", "c"),
 "eə": ("r-air", "c"), "ʊə": ("r-ure", "c"), "iə": ("r-ear", "c"), "ə": ("schwa", "c"), "ɐ": ("schwa", "c"),
 "p": ("stop-p", "s"), "b": ("stop-b", "s"), "t": ("stop-t", "s"), "d": ("stop-d", "s"), "k": ("stop-ck", "s"), "ɡ": ("stop-g", "s"),
 "dʒ": ("stop-j", "s"), "tʃ": ("digraph-ch", "s"),
 "w": ("cons-w", "c"), "j": ("cons-y", "c"), "f": ("cons-f", "c"), "s": ("cons-s", "c"), "ʃ": ("digraph-sh", "c"), "θ": ("digraph-th-quiet", "c"),
 "v": ("cons-v", "c"), "z": ("cons-z", "c"), "ð": ("digraph-th-voiced", "c"), "ʒ": ("digraph-zh", "c"), "h": ("cons-h", "c"),
 "m": ("cons-m", "c"), "n": ("cons-n", "c"), "ŋ": ("digraph-ng", "c"), "l": ("cons-l", "c"), "ɹ": ("cons-r", "c")}
UNVOICED = {"cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h"}
VFRIC = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}
STOPV = {"stop-p", "stop-ck", "stop-t", "digraph-ch"}
VOWELS = {"short-a", "short-e", "short-i", "short-o", "short-u", "short-oo", "long-a", "long-e", "long-i", "long-o", "long-oo", "aw-au", "oi-oy", "ow-ou",
          "r-ar", "r-or", "r-er", "r-ear", "r-air", "r-ure", "schwa"}
AW = re.compile(r"(aw|au|ough|all|alk|alt|alc|ald|alw|alm|^al)"); RR = re.compile(r"(or|oar|oor|our|ore|ar)")
def or_aw(word):
    if AW.search(word): return "aw-au"
    if RR.search(word): return "r-or"
    return None
def klass(s):
    if s in UNVOICED: return "unvoiced_fricative"
    if s in VFRIC: return "voiced_fricative"
    if s in VOWELS: return "vowel"
    if s.startswith("stop-") or s == "digraph-ch": return "stop"
    return "sonorant"
def fade(y, ms=12):
    n = min(int(SR * ms / 1000), len(y) // 2); y = y.copy(); y[:n] *= np.linspace(0, 1, n); y[len(y) - n:] *= np.linspace(1, 0, n); return y
def db(x): return 20 * np.log10(np.maximum(x, 1e-9))
def main():
    P, A, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
    sh, nsh = (map(int, sys.argv[4].split("/")) if len(sys.argv) > 4 else (0, 1))
    os.makedirs(OUT + "/cand_wavs", exist_ok=True)
    phones = {}
    for l in open(P):
        r = json.loads(l); phones[r["utt"]] = r
    fo = open(f"{OUT}/cands_{sh}.jsonl", "w"); stat = collections.Counter()
    for ln, l in enumerate(open(A)):
        if ln % nsh != sh: continue
        al = json.loads(l); pr = phones[al["utt"]]; y, sr = sf.read(f"{WAV}/{al['utt']}.wav", dtype="float32"); assert sr == SR
        N = len(y); dur = N / SR
        hop = int(0.01 * SR); fr = np.array([np.sqrt(np.mean(y[i:i + 2 * hop] ** 2) + 1e-12) for i in range(0, max(1, N - 2 * hop), hop)])
        edb = db(fr); floor = np.percentile(edb, 5); peak = np.percentile(edb, 99)
        speech_thr = min(max(floor + 12, peak - 50), peak - 30)
        low = edb < speech_thr
        # pause mask: runs of low frames >= 6 (60 ms)
        pause = np.zeros(len(low), bool); i = 0
        while i < len(low):
            if low[i]:
                j = i
                while j < len(low) and low[j]: j += 1
                if j - i >= 6: pause[i:j] = True
                i = j
            else: i += 1
        snd = parselmouth.Sound(y.astype(np.float64), SR)
        pt = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500, voicing_threshold=0.5)
        voiced = pt.selected_array["frequency"] > 0; vt = pt.xs()
        def vfrac(t0, t1):
            m = (vt >= t0) & (vt <= t1); return float(voiced[m].mean()) if m.any() else 0.0
        def in_pause(t): k = min(int(t / 0.01), len(pause) - 1); return bool(pause[k])
        def next_pause_start(t, lim):  # first pause frame at/after t within lim sec, else None
            for k in range(max(0, int(t / 0.01)), min(len(pause), int((t + lim) / 0.01))):
                if pause[k]: return k * 0.01
            return None
        def last_pause_end(t, lim):
            for k in range(min(len(pause) - 1, int(t / 0.01)), max(-1, int((t - lim) / 0.01)), -1):
                if pause[k]: return (k + 1) * 0.01
            return None
        U = al["units"]; W = pr["words"]
        # espeak writes the r-diphthongs as two units (i + ə, ʊ + ə): merge them so r-ear / r-ure can be cut
        U2 = []; k = 0
        while k < len(U):
            u = U[k]; n2 = U[k + 1] if k + 1 < len(U) else None
            if n2 and n2["wi"] == u["wi"] and n2["ui"] == u["ui"] + 1 and W[u["wi"]]["units"][u["ui"]]["u"] in ("i", "ʊ") and W[n2["wi"]]["units"][n2["ui"]]["u"] == "ə":
                wd = W[u["wi"]]["w"]; first = W[u["wi"]]["units"][u["ui"]]["u"]
                ok = (first == "i" and re.search(r"(ear|eer|ere|ier|eir)", wd) and W[u["wi"]]["units"][u["ui"]]["st"] > 0) or (first == "ʊ" and re.search(r"(ure|our|oor)", wd))
                if ok:
                    m = dict(u); m["a"] = u["a"]; m["b"] = n2["b"]; m["conf"] = min(u["conf"], n2["conf"]); m["merged"] = "iə" if first == "i" else "ʊə"; m["ulast"] = n2["ui"]; U2.append(m); k += 2; continue
            U2.append(u); k += 1
        U = U2
        tc = lambda i: i * 0.02 + 0.0125
        for k, u in enumerate(U):
            w = W[u["wi"]]; un = w["units"][u["ui"]]; sym = u.get("merged") or un["u"]
            if sym not in SOUND_MAP: continue
            sid, kind = SOUND_MAP[sym]; word = w["w"]
            if sid == "@or_aw":
                sid = or_aw(word)
                if sid is None: stat["skip_or_spelling"] += 1; continue
            if "ɪə" in sym and False: pass
            ta, tb = tc(u["a"]), tc(u["b"])
            prev = U[k - 1] if k else None; nxt = U[k + 1] if k + 1 < len(U) else None
            left = (tc(prev["b"]) + ta) / 2 if prev else ta - 0.08; right = (tb + tc(nxt["a"])) / 2 if nxt else tb + 0.08
            left = max(left, ta - 0.15, 0); right = min(right, tb + 0.15, dur)
            # clip to non-pause
            while left < ta and in_pause(left): left += 0.01
            while right > tb and in_pause(right): right -= 0.01
            is_last_in_word = u.get("ulast", u["ui"]) == len(w["units"]) - 1; is_first_in_word = u["ui"] == 0
            # position: pause after / before
            after = next_pause_start(tb, 0.12); before = last_pause_end(ta, 0.12)
            pre_pause = bool(is_last_in_word and (after is not None or tb > dur - 0.25 or w["punct"] != ""))
            post_pause = bool(is_first_in_word and (before is not None or ta < 0.25))
            pos = "pre_pause" if pre_pause else ("post_pause" if post_pause else ("word_final" if is_last_in_word else ("word_initial" if is_first_in_word else "medial")))
            stress = un["st"]; conf = u["conf"]
            rec = dict(utt=al["utt"], speaker=al["speaker"], gender=pr["gender"], accent=pr["accent"], sound=sid, unit=sym, word=word, position=pos,
                       stress=stress, conf=round(conf, 3), mode=pr["mode"])
            cut = None
            if kind == "c":
                span = right - left
                if span < 0.04: stat["span_too_short"] += 1; continue
                cs = left + 0.15 * span - 0.02; ce = right - 0.15 * span + 0.02
                cs = max(cs, left - 0.01); ce = min(ce, right + 0.01); cs = max(cs, 0); ce = min(ce, dur)
                lab = "cut"
                mind = 0.11 if sid in VOWELS else 0.09
                cut = (cs, ce)
                full = (max(left - 0.005, 0), min(right + 0.005, dur))
            else:
                full = None
                # stops/affricates: only before a pause (final) or after silence (initial) with a real burst
                if not (pre_pause or post_pause): stat["stop_not_at_pause"] += 1; continue
                if is_last_in_word and not pre_pause: stat["stop_not_at_pause"] += 1; continue
                w0, w1 = int((ta - 0.06) * SR), int((tb + 0.07) * SR); seg = y[max(0, w0):min(N, w1)]
                if len(seg) < 600: continue
                f, t, Z = stft(seg, SR, nperseg=88, noverlap=44); hf = db(np.sqrt((np.abs(Z[f > 2000]) ** 2).sum(0) + 1e-12)); tt = t + max(0, w0) / SR
                if len(hf) < 4: continue
                rise = hf[1:] - hf[:-1]; j = int(rise.argmax())
                if rise[j] < 10 or hf[j + 1] < floor - 30 + 25: stat["stop_no_burst"] += 1; continue
                burst = tt[j + 1]
                if pre_pause and is_last_in_word and not (post_pause and len(w["units"]) == 1):
                    pe = next_pause_start(burst, 0.3); mx = burst + (0.16 if sid == "digraph-ch" or sid == "stop-j" else 0.09)
                    end = min(mx, pe if pe is not None else mx, dur); lab = "stop_cut_final"
                else:
                    vo = None
                    for kk in range(int((burst + 0.005) / 0.01), len(voiced)):
                        if voiced[kk]: vo = vt[kk]; break
                    mx = burst + (0.16 if sid in ("digraph-ch", "stop-j") else 0.10)
                    end = min(mx, vo if vo is not None else mx, tc(nxt["a"]) - 0.01 if nxt else mx, dur); lab = "stop_cut_initial"
                cs = max(0, burst - 0.012); ce = end
                if ce - cs < 0.04: stat["stop_too_short"] += 1; continue
                cut = (cs, ce); rec["burst_t"] = round(float(burst), 3)
            def evaluate(cs, ce):
                seg = y[int(cs * SR):int(ce * SR)]
                if len(seg) < 400: return None
                rms_db = float(db(np.sqrt(np.mean(seg ** 2)))); vf = vfrac(cs, ce)
                f, t, Z = stft(seg, SR, nperseg=min(512, len(seg)), noverlap=min(256, len(seg) // 2)); mag = np.abs(Z).mean(1); cent = float((f * mag).sum() / (mag.sum() + 1e-9))
                pausefrac = float(pause[int(cs / 0.01):max(int(cs / 0.01) + 1, int(ce / 0.01))].mean()) if len(pause) else 0
                ck = {}
                ck["clipped_ok"] = bool(np.mean(np.abs(seg) > 0.985) < 0.001)
                ck["energy_ok"] = bool(rms_db > floor + 15)
                ck["no_pause_inside"] = bool(pausefrac < 0.25)
                cl = klass(sid)
                if cl == "unvoiced_fricative": ck["voicing_ok"] = vf <= 0.35
                elif cl == "voiced_fricative": ck["voicing_ok"] = vf >= 0.4
                elif cl in ("vowel", "sonorant"): ck["voicing_ok"] = vf >= 0.7
                elif cl == "stop": ck["voicing_ok"] = (vf <= 0.5) if sid in STOPV else True
                if sid == "cons-s": ck["centroid_ok"] = cent > 4500
                elif sid == "digraph-sh": ck["centroid_ok"] = 2200 < cent < 5800
                elif sid == "cons-h": ck["centroid_ok"] = True
                ck["pass"] = bool(all(ck.values()))
                return seg, rms_db, vf, cent, ck
            opts = ([("full", full)] if full else []) + [("core" if full else "burst", cut)]
            if kind == "c" and not [1 for _, (a_, b_) in opts if b_ - a_ >= (0.11 if sid in VOWELS else 0.09)]: stat["too_short_" + klass(sid)] += 1; continue
            chosen = None
            for nm, (cs, ce) in opts:
                if ce - cs < (0.11 if sid in VOWELS else 0.09) and kind == "c": continue
                ev = evaluate(cs, ce)
                if ev is None: continue
                if chosen is None: chosen = (nm, cs, ce, ev)   # keep first as the one reported if all fail
                if ev[4]["pass"]: chosen = (nm, cs, ce, ev); break
            if chosen is None: stat["too_short_" + klass(sid)] += 1; continue
            nm, cs, ce, (seg, rms_db, vf, cent, ck) = chosen
            rec.update(start=round(cs, 4), end=round(ce, 4), dur=round(ce - cs, 4), span=nm, label=lab, rms_db=round(rms_db, 1), floor_db=round(float(floor), 1), voiced_frac=round(vf, 2), centroid=round(cent), checks=ck)
            fn = f"{al['utt']}_{k:03d}_{sid}.wav"; rec["cand"] = fn
            sf.write(f"{OUT}/cand_wavs/{fn}", fade(seg), SR, subtype="FLOAT"); fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); stat["cand_" + ("pass" if ck["pass"] else "fail")] += 1
    json.dump(stat, open(f"{OUT}/stat_{sh}.json", "w"))
    print(dict(stat))
if __name__ == "__main__": main()
