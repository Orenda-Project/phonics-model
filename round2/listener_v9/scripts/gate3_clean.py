"""Gate 3 corrected: split correct clips of t2_ph by the phone recogniser label of the SOURCE clip (t2/ph_labels.tsv, from phrec_ph.py).  Reads logs/gate3_ph_raw.pkl (from gate3_ph.py)."""
import pickle, collections, numpy as np, sys
V9 = "."; raw = pickle.load(open("logs/gate3_ph_raw.pkl", "rb")); lab = {}
for l in open("t2/ph_labels.tsv"):
    i, st, kind, snd, ph, lb = l.rstrip("\n").split("\t"); lab[(i, kind)] = lb
groups = {"vowel heard (VOWEL+NOTARGET_VOWEL)": ("VOWEL", "NOTARGET_VOWEL"), "CLEAN strict (target heard, no vowel after)": ("CLEAN",), "CLEAN lenient (no vowel anywhere)": ("CLEAN", "NOTARGET_NOVOWEL")}
names = list(raw)
for kind in ("src", "ph"):
  print("== labels from", kind, "clip")
  for strat in ("ph_chk_vc", "ph_t1c"):
    for g, ls in groups.items():
        line = []
        for n in names:
            rr = [r for r in raw[n]["t2_ph"] if r[0] == strat and r[2] and r[1] == "pos" and lab[(r[5], kind)] in ls]
            line.append(f"{n} {100*np.mean([r[3] for r in rr]):.1f} ({sum(r[3] for r in rr)}/{len(rr)})" if rr else f"{n} -")
        print(f"{strat:10s} {g:46s}", " | ".join(line))
