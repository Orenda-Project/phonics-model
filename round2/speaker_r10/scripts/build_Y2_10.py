"""metadata_Y2.csv = metadata_Y + trimmed flag-249 cut-outs (trim_cuts10.py, cv3_ files) as flag-250 rows. Prints counts per sound."""
import os, collections
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); D = f"{S}/data/mix"; W = f"{D}/wavs"
tr = {}
for l in open(f"{D}/trimY2/trim.tsv"):
    t = l.rstrip("\n").split("\t")
    if t[2].startswith("trim"): tr[t[0]] = t[1:3]
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_Y.csv")]; out = list(rows); C = collections.Counter()
for l in rows:
    f, s, p = l.split("|")
    if f in tr:
        g = "cv3_" + f[4:]
        if not os.path.lexists(f"{W}/{g}"): os.symlink(f"{D}/trimY2/wavs/cv3_{f}", f"{W}/{g}")
        out.append(f"{g}|{s}|{p.replace(' 249 ', ' 250 ', 1)}"); C[tr[f][0]] += 1
open(f"{D}/metadata_Y2.csv", "w").write("\n".join(out) + "\n")
print(f"Y rows {len(rows)} -> Y2 rows {len(out)}; added {sum(C.values())}"); [print(k, v) for k, v in sorted(C.items())]
