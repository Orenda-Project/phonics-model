"""equal-CLEAN table: for each model, scale thresholds by a so that CLEAN ~ target (default 59.0, td5b ship level); print near-wrong, consonant-CLEAN, all-CLEAN at that scale.  python -I gb_eq.py [target] MODEL..."""
import csv, sys, numpy as np
a0 = sys.argv[1:]; tgt = float(a0[0]) if a0 and a0[0].replace(".", "").isdigit() else 59.0; names = [x for x in a0 if not x.replace(".", "").isdigit()]
L = {}
for f in ("G3_LABELS.tsv", "G3NNP_LABELS.tsv"):
    for r in csv.DictReader(open("g3/" + f), delimiter="\t"): L[r["gid"]] = r
OK = ("CLEAN", "VHEARD", "NOTARGET_NOVOWEL"); S = list(csv.DictReader(open("g3/GB_SCORES.tsv"), delimiter="\t"))
def sel(m, kind, cons=False):
    o = []
    for r in S:
        if r["model"] != m or r["kind"] != kind: continue
        if kind == "own":
            l = L.get(r["gid"])
            if not l or not ((l["part"] == "T2H" and l["ph_label"] in OK) or (l["part"] == "NNP" and l["ph_label"] in ("CLEAN", "VHEARD"))): continue
            if cons and not l["sound"].startswith(("stop", "cons", "digraph", "extra")): continue
        o.append((float(r["pc"]), float(r["thr_ship"])))
    return np.array(o)
for m in names:
    o, n, c = sel(m, "own"), sel(m, "near"), sel(m, "own", True); best = None
    for a in np.linspace(0.5, 1.6, 441):
        cl = 100 * np.mean(o[:, 0] >= o[:, 1] * a)
        if best is None or abs(cl - tgt) < abs(best[1] - tgt): best = (a, cl)
    a = best[0]; print(f"{m}: scale {a:.3f} CLEAN {best[1]:.1f} consonants {100*np.mean(c[:,0]>=c[:,1]*a):.1f} near-wrong {100*np.mean(n[:,0]>=n[:,1]*a):.1f}")
