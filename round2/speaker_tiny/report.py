"""Markdown tables from out/<tag>/results.json.  python report.py TAG [TAG2 ...]"""
import json, sys, collections, numpy as np, csv
def mean(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]; return float(np.mean(x)) if x else float("nan")
tags = sys.argv[1:]
for tag in tags:
    R = json.load(open(f"out/{tag}/results.json")); rows = R["rows"]; S = R["summary"]
    print(f"\n## {tag}\n")
    print("| set | n | MCD (dB, approx) | MR-STFT dist | critic v2 top-1 | top-3 | listener v3 top-1 | top-3 | mean p (v3) | length (s) |\n|---|---|---|---|---|---|---|---|---|---|")
    fl = S["floor_real_vs_real"]; print(f"| real take vs another real take (floor) | {fl['n']} | {fl['mcd']:.1f} | {fl['mrs']:.2f} | | | | | | |")
    for k, v in S.items():
        if k == "floor_real_vs_real": continue
        f = lambda x, d=2: "" if x is None else f"{x:.{d}f}"
        print(f"| {k} | {v['n']} | {f(v['mcd'],1)} | {f(v['mrs'])} | {f(v['top1'])} | {f(v['top3'])} | {f(v.get('v3_top1'))} | {f(v.get('v3_top3'))} | {f(v.get('v3_p'))} | {f(v['dur'])} |")
    real = {r["name"]: r for r in rows if r["set"].startswith("real_")}
    print("\nNoise, voiced sounds only (vowels, m n ng l r w y v z th-voiced zh), synthetic minus its own real reference (paired). Positive HNR difference = cleaner than real.\n")
    print("| set | n | HNR dB: model | HNR dB: real ref | paired diff | noise floor dB (10th pct frame re peak): model | real | paired diff |\n|---|---|---|---|---|---|---|---|")
    for st in ("take", "pair", "take_conv", "pair_conv", "pair_v", "val_alice", "val_v01", "val_v03", "val_v08", "val_emma", "val_rd_t001"):
        rs = [r for r in rows if r["set"] == st and r.get("ref") in real and r["m"]["hnr"] is not None and real[r["ref"]]["m"]["hnr"] is not None]
        V = [r for r in rs if r["sid"] in set(json.load(open("data/vowel_voiced.json")))] if False else rs
        # voiced filter: reference voiced fraction > 0.7
        V = [r for r in rs if real[r["ref"]]["m"]["voiced"] > 0.7]
        if not V: continue
        a = [r["m"]["hnr"] for r in V]; b = [real[r["ref"]]["m"]["hnr"] for r in V]; c = [r["m"]["floor_db"] for r in V]; d = [real[r["ref"]]["m"]["floor_db"] for r in V]
        print(f"| {st} | {len(V)} | {mean(a):.1f} | {mean(b):.1f} | {mean(a)-mean(b):+.1f} | {mean(c):.1f} | {mean(d):.1f} | {mean(c)-mean(d):+.1f} |")
    # per sound: pooled over take/pair/val_alice
    print("\nPer sound (listener p of the intended sound; MCD to real; length):\n")
    print("| sound | tiny p (val, Alice) | real val p | Piper r1 p | tiny MCD | Piper MCD | tiny len | real len | tiny HNR | real HNR | Piper HNR |\n|---|---|---|---|---|---|---|---|---|---|---|")
    by = collections.defaultdict(dict)
    for r in rows:
        if r["set"] in ("val_alice", "piper", "real_val"): by[r["sid"]][r["set"]] = r
    worst = []
    for s, d in by.items():
        t, p, rv = d.get("val_alice"), d.get("piper"), d.get("real_val")
        if not t or not rv: continue
        g = lambda r, k: (r.get(k) if r else None)
        worst.append((rv.get("p3", 0) - t.get("p3", 0), s))
        h = lambda r: "" if r is None or r["m"]["hnr"] is None else f"{r['m']['hnr']:.1f}"
        print(f"| {s} | {g(t,'p3'):.2f} | {g(rv,'p3'):.2f} | {('%.2f' % g(p,'p3')) if p else ''} | {g(t,'mcd'):.1f} | {('%.1f' % g(p,'mcd')) if p else ''} | {t['m']['dur']:.2f} | {rv['m']['dur']:.2f} | {h(t)} | {h(rv)} | {h(p)} |")
    worst.sort(reverse=True)
    print("\nWorst 10 sounds (real val p minus tiny p, biggest first):", ", ".join(f"{s} ({g:+.2f})" for g, s in worst[:10]))

# ---- round 3 extras: formant movement and fricative spectra next to real clips
for tag in tags:
    R = json.load(open(f"out/{tag}/results.json"))["rows"]
    sets = [s for s in ("real_val", "val_alice", "val_v01", "val_v08", "val_v03") if any(r["set"] == s for r in R)]
    GL = ["oi-oy", "ow-ou", "long-a", "long-i", "long-o", "r-ear", "r-air", "r-ure", "long-e", "long-oo", "aw-au", "r-ar", "r-or", "r-er"]
    print(f"\n### {tag}: formant movement, F2(80%) - F2(20%) in Hz and F1 (median over clips; real = T1 website clips). A moving sound should show |dF2| well above 0.\n")
    print("| sound | " + " | ".join(f"{s} dF1 / dF2" for s in sets) + " |\n|---|" + "---|" * len(sets))
    for sd in GL:
        cells = []
        for s in sets:
            d1, d2 = [], []
            for r in R:
                if r["set"] == s and r["sid"] == sd and r["m"].get("formants"):
                    f = r["m"]["formants"]
                    if all(v is not None for v in (f[0][0], f[2][0], f[0][1], f[2][1])): d1.append(f[2][0] - f[0][0]); d2.append(f[2][1] - f[0][1])
            cells.append(f"{np.median(d1):+.0f} / {np.median(d2):+.0f} (n={len(d1)})" if d1 else "")
        print(f"| {sd} | " + " | ".join(cells) + " |")
    print(f"\n### {tag}: fricatives and affricates, centre of gravity (Hz) / share of energy above 4 kHz\n")
    print("| sound | " + " | ".join(sets) + " |\n|---|" + "---|" * len(sets))
    for sd in ("cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "digraph-ch", "stop-j", "cons-h"):
        cells = []
        for s in sets:
            v = [(r["m"]["cog"], r["m"]["hf4"]) for r in R if r["set"] == s and r["sid"] == sd and r["m"].get("cog")]
            cells.append(f"{np.mean([a for a, _ in v]):.0f} / {np.mean([b for _, b in v]):.2f}" if v else "")
        print(f"| {sd} | " + " | ".join(cells) + " |")
