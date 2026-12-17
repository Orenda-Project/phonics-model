"""metadata_Y3.csv = metadata_Y with the phone-checked flag-250 consonant clips (all 18 consonants of cleanvow_all10: kept, cut, cv2_, cp_ rows) oversampled x3 (two extra copies, symlinks d1_/d2_).
Idea: the ~16k VCTK sentences swamp the 'alone' signal and pull the vowel back in as steps go on. Vowels, stops, flag 249 and 251 rows untouched. DRAFT: not started; run only if Y_4000 on the 3-draw test is still worse than Y_1000."""
import os, json, collections
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); D = f"{S}/data/mix"; W = f"{D}/wavs"
ids = json.load(open(os.path.expanduser("~/kamal/phonics-model/round2/speaker_piper/scripts/ids2.json"))); key = {" ".join(map(str, b[2:])): s for s, b in ids.items()}
CONS = {"cons-m", "cons-n", "digraph-ng", "cons-l", "cons-r", "cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-zh", "digraph-th-voiced", "cons-y", "cons-w", "cons-h", "extra-qu", "extra-x"}
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_Y.csv")]; out = list(rows); C = collections.Counter()
for l in rows:
    f, s, p = l.split("|")
    if " 250 " not in p: continue
    r = p.split(" 250 ", 1)[1]; sid = key.get(r[2:] if r.startswith("0 ") else r)
    if sid not in CONS: continue
    for k in ("d1_", "d2_"):
        if not os.path.lexists(f"{W}/{k}{f}"): os.symlink(os.path.realpath(f"{W}/{f}"), f"{W}/{k}{f}")
        out.append(f"{k}{f}|{s}|{p}")
    C[sid] += 1
open(f"{D}/metadata_Y3.csv", "w").write("\n".join(out) + "\n")
print(f"Y rows {len(rows)} -> Y3 rows {len(out)}; consonant flag-250 clips copied x2: {sum(C.values())}"); [print(f"{k:18s} {v} -> {3*v}") for k, v in sorted(C.items())]
