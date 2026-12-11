"""Build refdata/manifest.jsonl (+ known_wrong, unreviewed_synth) on spark from clips we already hold.
Run on spark from ~/kamal/phonics-model:  .venv-a/bin/python refdata/build_refdata.py
All sources are read-only; outputs are mono 22050 Hz 16-bit wav under refdata/clips/ (and clips_unreviewed/).
Tier = research (internal, never shipped). No real names: speaker labels only.
"""
import csv, json, os, sys, glob, shutil
import numpy as np, soundfile as sf, librosa

SR = 22050
ROOT = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~/kamal")
INV = {r["sid"]: r for r in csv.DictReader(open(os.path.join(ROOT, "..", "inventory", "en.tsv"), encoding="utf-8"), delimiter="\t")} \
    if os.path.exists(os.path.join(ROOT, "..", "inventory", "en.tsv")) else {}
if not INV:
    INV = {r["sid"]: r for r in csv.DictReader(open(os.path.join(ROOT, "en.tsv"), encoding="utf-8"), delimiter="\t")}

HUM = {"A": "short-a", "B": "stop-b", "C": "stop-ck", "D": "stop-d", "E": "short-e", "F": "cons-f", "G": "stop-g", "H": "cons-h",
       "I": "short-i", "K": "stop-ck", "L": "cons-l", "M": "cons-m", "N": "cons-n", "O": "short-o", "P": "stop-p",
       "Q": "extra-qu", "R": "cons-r", "S": "cons-s", "T": "stop-t", "U": "short-u", "V": "cons-v", "W": "cons-w",
       "X": "extra-x", "Y": "cons-y"}
JUG = {"a": "short-a", "b": "stop-b", "c": "stop-ck", "d": "stop-d", "e": "short-e", "f": "cons-f", "g": "stop-g",
       "h": "cons-h", "i": "short-i", "j": "stop-j", "l": "cons-l", "m": "cons-m", "n": "cons-n", "o": "short-o",
       "p": "stop-p", "q": "extra-qu", "r": "cons-r", "s": "cons-s", "t": "stop-t", "u": "short-u", "w": "cons-w",
       "x": "extra-x", "y": "cons-y"}
RC = {"air": "r-air", "a-long": "long-a", "ar": "r-ar", "a-short": "short-a", "b": "stop-b", "ch": "digraph-ch",
      "d": "stop-d", "ear": "r-ear", "e-long": "long-e", "er": "r-er", "e-short": "short-e", "f": "cons-f",
      "g": "stop-g", "h": "cons-h", "i-long": "long-i", "i-short": "short-i", "j": "stop-j", "k": "stop-ck",
      "l": "cons-l", "m": "cons-m", "ng": "digraph-ng", "n": "cons-n", "oi": "oi-oy", "o-long": "long-o",
      "oo-long": "long-oo", "oo-short": "short-oo", "or": "r-or", "o-short": "short-o", "ow": "ow-ou", "p": "stop-p",
      "qu": "extra-qu", "r": "cons-r", "schwa": "schwa", "sh": "digraph-sh", "s": "cons-s",
      "th": "digraph-th-quiet", "th_v": "digraph-th-voiced", "t": "stop-t", "u-long": "long-oo", "ure": "r-ure",
      "u-short": "short-u", "v": "cons-v", "w": "cons-w", "x": "extra-x", "y": "cons-y", "zh": "digraph-zh", "z": "cons-z"}

# Hand-chosen cut windows (seconds in the original file) for clips where the automatic split failed.
# Chosen by reading the 10 ms energy envelope and the >3 kHz / <1 kHz band energy (see refdata/REPORT.md).
HAND = {
    "F": [(0.22, 0.80), (1.82, 2.30)],   # f: >3 kHz noise rises at 0.30 and 1.90, falls at 0.72 and 2.22
    "P": [(0.58, 1.00), (1.82, 2.20)],   # p: bursts at 0.65 and 1.88, short breathy tails
    "M": [(0.52, 1.25), (1.96, 2.80)],   # m: nasal murmur 0.60-1.15 and 2.05-2.72
    "U": [(0.12, 0.62), (1.60, 2.12)],   # u: bursts + vowel at 0.18-0.55 and 1.66-2.05
}
# Takes counted by eye from the envelope plots (A B E K L Q W have one take, the rest two). Used as a check on the auto cutter.
EXPECT = {l: 2 for l in HUM}
EXPECT.update({l: 1 for l in "ABEKLQW"})


def load_mono(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def fade(y, ms=10):
    n = int(SR * ms / 1000)
    y = y.copy()
    if len(y) > 2 * n:
        y[:n] *= np.linspace(0, 1, n)
        y[-n:] *= np.linspace(1, 0, n)
    return y


def write(path, y):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(y, -1, 1), SR, subtype="PCM_16")


def env_db(y, hop=110):
    n = len(y) // hop
    return 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)


def auto_cut(y, hop=110):
    """Adaptive-threshold energy cutter. Returns [(t0, t1)] seconds."""
    e = env_db(y, hop)
    k = 5
    es = np.convolve(np.pad(e, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    floor, peak = np.percentile(es, 10), es.max()
    thr = floor + 0.35 * (peak - floor)
    act = es > thr
    segs, s = [], None
    for i, a in enumerate(act):
        if a and s is None:
            s = i
        if not a and s is not None:
            segs.append([s, i]); s = None
    if s is not None:
        segs.append([s, len(act)])
    merged = []
    for a, b in segs:  # merge gaps shorter than 150 ms, drop blips shorter than 60 ms
        if merged and (a - merged[-1][1]) * hop / SR < 0.15:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    merged = [(a, b) for a, b in merged if (b - a) * hop / SR >= 0.06]
    out = []
    for j, (a, b) in enumerate(merged):
        t0, t1 = a * hop / SR - 0.06, b * hop / SR + 0.12
        if j > 0:
            t0 = max(t0, (merged[j - 1][1] * hop / SR + a * hop / SR) / 2)
        if j + 1 < len(merged):
            t1 = min(t1, (b * hop / SR + merged[j + 1][0] * hop / SR) / 2)
        out.append((max(0.0, t0), min(len(y) / SR, t1)))
    return out


def rec(path, sid, spk, accent, source, y, status, **extra):
    d = {"path": os.path.relpath(path, ROOT), "sid": sid, "ipa": INV[sid]["ipa_uk"], "spk": spk, "accent": accent,
         "source": source, "duration": round(len(y) / SR, 3), "tier": "research", "status": status}
    d.update(extra)
    return d


def main():
    main_rows, wrong, unrev = [], [], []
    cutlog = {}
    # 1. human teacher letter clips
    for L, sid in sorted(HUM.items()):
        y = load_mono(os.path.join(HOME, "human-ak2", L + ".mp3"))
        # the spark copy of human-ak2 has .mp3 (44.1 kHz) and .wav (16 kHz); the mp3 is the better source
        if L in HAND:
            cuts, how = HAND[L], "hand"
        else:
            cuts, how = auto_cut(y), "auto"
        cutlog[L] = {"how": how, "n_found": len(cuts), "n_expected": EXPECT[L], "cuts": [[round(a, 3), round(b, 3)] for a, b in cuts]}
        for i, (a, b) in enumerate(cuts, 1):
            seg = fade(y[int(a * SR):int(b * SR)])
            p = os.path.join(ROOT, "clips", "human", f"{L}_{i}.wav")
            write(p, seg)
            main_rows.append(rec(p, sid, "spk_t001", "unknown", "human_ak2", seg, "real", take=i, src_file=f"{L}.mp3", cut_s=[round(a, 3), round(b, 3)], cut_how=how))
    json.dump(cutlog, open(os.path.join(ROOT, "human_cuts.json"), "w"), indent=1)
    # 2. reference course
    for k, sid in sorted(RC.items()):
        p0 = os.path.join(ROOT, "_src", "rc", k + ".mp3")
        y = load_mono(p0)
        p = os.path.join(ROOT, "clips", "rc", f"{k}.wav")
        write(p, y)
        note = "u-long mapped to long-oo (same as eval/run_refs.py); unverified" if k == "u-long" else ""
        main_rows.append(rec(p, sid, "spk_r001", "unknown", "readingcraft", y, "real", src_file=k + ".mp3", note=note))
    # 3. approved synthetic: no approval record exists (see REPORT.md) -> none added
    # 3b. unreviewed synthetic night takes (separate list)
    nm = json.load(open(os.path.join(ROOT, "_src", "night_manifest.json")))["accents"]
    for acc in ("uk", "us"):
        for sid, takes in nm[acc].items():
            for t in takes:
                # the studio's 2627 takes (all rounds); spark's night-run final/ holds only 2116 of them as wav
                src = os.path.join(ROOT, "_src", "night", acc, sid, f"{t['n']}.mp3")
                if not os.path.exists(src):
                    continue
                y = load_mono(src)
                p = os.path.join(ROOT, "clips_unreviewed", acc, sid, f"{t['n']}.wav")
                write(p, y)
                spk = f"{t['model'].lower().replace(' ', '_').replace('-', '')}:{t['voice'].replace(' ', '_')}"
                unrev.append(rec(p, sid, spk, acc, "night_synth", y, "unreviewed", take=t["n"], model=t["model"], text=t.get("text"), kind=t.get("kind"), mfcc_close_hint=t.get("close")))
    # 4. jugnu negatives
    for k, sid in sorted(JUG.items()):
        y = load_mono(os.path.join(ROOT, "_src", "jugnu", k + ".mp3"))
        p = os.path.join(ROOT, "clips", "jugnu", f"{k}.wav")
        write(p, y)
        wrong.append(rec(p, sid, "spk_j001", "unknown", "jugnu", y, "known_wrong", src_file=k + ".mp3"))
    for name, rows in (("manifest.jsonl", main_rows), ("known_wrong.jsonl", wrong), ("unreviewed_synth.jsonl", unrev)):
        with open(os.path.join(ROOT, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({"main": len(main_rows), "known_wrong": len(wrong), "unreviewed_synth": len(unrev)})


if __name__ == "__main__":
    main()
