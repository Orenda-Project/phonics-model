"""GAUNTLET L diag (12-21): where does a teacher lose T2 oracle accept?  python -I gl_diag.py NAME[+NAME2+...] ...   ('+' = equal-weight mean of verifier logits = ensemble)
Prints: oracle accept at T2 macro WA 10% (analyze_t2.accept_at_wa), accept per subset and WA per type at that threshold, and the same oracle number on the p7 VALIDATION pool (val-side metric for model picking; T2 is report-only)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv[1:]; sys.argv = sys.argv[:1]
import analyze_t2 as A
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def sc(name, s): return np.mean([lg(np.load(f"{A.T}/preds/{n}__{s}.npz")["pc"][:, 0].astype(float)) for n in name.split("+")], 0)
P = A.M["p7"]; TYp = P["type"]; STp = P["set"]; CDp = P["cond"]
def p7_oracle(s):
    best = None
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 801))):
        ok = s >= t; wa = np.mean([ok[(TYp == ty)].mean() for ty in A.NEGT if (TYp == ty).any()])
        if wa <= 0.10: best = ok[TYp == "pos"].mean(); break
    return best
NV = np.zeros(len(A.TY2), bool)   # real Chaski 'correct' clips where the phone recogniser hears a vowel after the consonant ("muh"): the real-muh gate wants these REJECTED, T2 counts them as positives
for l in open(A.T + "/natural_av_set.tsv"):
    p = l.rstrip("\n").split("\t")
    if p[6] == "NAT_VOWEL": NV[int(p[0])] = True
for name in argv:
    s = sc(name, "t2"); m = A.accept_at_wa(s); grid = np.unique(np.quantile(s, np.linspace(0, 1, 801)))
    thr = next(t for t in grid if A.metrics(s >= t)["wa"] <= 0.10); ok = s >= thr
    print(f"\n== {name}: T2 oracle {100*m['acc']:.1f}  WA by type " + " ".join(f"{k}:{100*v:.1f}" for k, v in m["wa_by_type"].items()) + f" | p7(val) oracle {100*p7_oracle(sc(name, 'p7')):.1f}")
    m2 = A.accept_at_wa(s, idx=~NV); print(f"   real-muh (NAT_VOWEL, n={int(NV.sum())}) accepted at the oracle threshold: {100*ok[NV].mean():.1f}%  |  T2 oracle WITHOUT those {int(NV.sum())} positives (n={int(((A.TY2=='pos')&~NV).sum())}): {100*m2['acc']:.1f}")
    print("   subsets acc/wa/npos: " + " | ".join(f"{n} {100*A.metrics(ok, x)['acc']:.1f}/{100*(A.metrics(ok, x)['wa'] or 0):.1f}/{int((x & (A.TY2=='pos')).sum())}" for n, x in A.SUBSETS.items()))
