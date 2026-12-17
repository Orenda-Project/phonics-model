"""Run Y data: metadata_X2 -> metadata_Y.
For every consonant sound in cleanvow_all10's map: flag-250 rows keep (no vowel heard) / swap to the cut file (cv2_) / drop (vowel kept after cut attempt).
Clean flag-249 VCTK cut-outs of those sounds (cutclean; plus cutnocons when a sound has fewer than 60 cutclean) are ADDED a second time as flag-250 rows (cp_ files, symlinks).
Vowels, stops, flag-249 and flag-251 rows are untouched. Prints per-sound counts. usage: build_Y10.py"""
import os, glob, collections
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); D = f"{S}/data/mix"; W = f"{D}/wavs"
act = {}; sidof = {}
for f in glob.glob(f"{D}/cleanvowY/map*.tsv"):
    for l in open(f):
        t = l.rstrip("\n").split("\t"); act[t[0]] = t[2]; sidof[t[0]] = t[1]
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_X2.csv")]
out = []; C = collections.defaultdict(collections.Counter); cuts = collections.defaultdict(list)
for l in rows:
    f, s, p = l.split("|"); a = act.get(f)
    if a is None: out.append(l); continue
    sid = sidof[f]
    if a in ("keep", "keep_nocons", "keep_cv"): out.append(l); C[sid]["250_kept"] += 1
    elif a == "cut":
        out.append(f"cv2_{f}|{s}|{p}"); C[sid]["250_cut"] += 1
        if not os.path.lexists(f"{W}/cv2_{f}"): os.symlink(f"{D}/cleanvowY/wavs/cv2_{f}", f"{W}/cv2_{f}")
    elif a == "drop": C[sid]["250_dropped"] += 1
    else:  # flag-249 cut-outs stay as they are; clean ones are also re-used as 250
        out.append(l); C[sid]["249_" + a] += 1; cuts[sid].append((a, f, s, p))
add = 0
for sid, L in cuts.items():
    clean = [x for x in L if x[0] == "cutclean"]
    use = clean if len(clean) >= 60 else clean + [x for x in L if x[0] == "cutnocons"]
    for a, f, s, p in use:
        g = "cp_" + f[4:]; p2 = p.replace(" 249 ", " 250 ", 1)
        if not os.path.lexists(f"{W}/{g}"): os.symlink(os.path.realpath(f"{W}/{f}"), f"{W}/{g}")
        out.append(f"{g}|{s}|{p2}"); C[sid]["250_added_from_cuts"] += 1; add += 1
open(f"{D}/metadata_Y.csv", "w").write("\n".join(out) + "\n")
print(f"X2 rows {len(rows)} -> Y rows {len(out)}; added {add}")
tot = collections.Counter()
for sid in sorted(C): print(f"{sid:18s}", dict(C[sid])); tot.update(C[sid])
print("TOTAL", dict(tot))
