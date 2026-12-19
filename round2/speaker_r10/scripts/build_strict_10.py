"""Speaker families (a) strict-clean and (b) weak-sound focus, 2026-12-19. Builds data/mix/metadata_Ys.csv and data/mix/metadata_Yw.csv from metadata_Y6.csv.
Needs: cleanvowY/map*.tsv (cleanvow_all10: phone-recogniser verdict for 18 consonants) and strictY/{stops.tsv,cuts.tsv} (strict_scan10.py: stops / ch rows and re-cut weak-sound VCTK cuts).
Ys = Y6 minus every flag-250 consonant/stop clip where the phone recogniser hears a VOWEL (stops: dirty, dropped) and minus 'nocons' clips (no vowel heard but the target not named) once a sound has >= NOCONS_FLOOR (150) proven-clean clips;
     plus the re-cut weak-sound VCTK cuts (cq_, vowel removed, re-checked) as flag-250 rows. A sound never falls below MIN_KEEP clips (the cleanest are kept first).
Yw = Ys + extra copies (w1_, w2_ ... symlinks) of the clean flag-250 clips of the weak sounds l y ng r w qu zh th-quiet, enough copies to reach ~WEAK_TARGET effective clips per sound (cap WEAK_MAXCOPY).
usage: build_strict_10.py  (prints the per-sound table)"""
import os, sys, json, glob, collections
KM = os.path.expanduser("~/kamal/phonics-model"); S = f"{KM}/round2/speaker_r10"; D = f"{S}/data/mix"; W = f"{D}/wavs"
NOCONS_FLOOR, MIN_KEEP, MIN_KEEP_STOP, WEAK_TARGET, WEAK_MAXCOPY, POOL_MIN = 150, 40, 80, 240, 8, 40   # stops: the recogniser hears a schwa release after almost every one, and the x3 gate does not test stops, so keep a bigger floor
WEAK = ["cons-l", "cons-y", "digraph-ng", "cons-r", "cons-w", "extra-qu", "digraph-zh", "digraph-th-quiet"]
CONS = {"cons-m", "cons-n", "digraph-ng", "cons-l", "cons-r", "cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-zh", "digraph-th-voiced", "cons-y", "cons-w", "cons-h", "extra-qu", "extra-x",
        "stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
ids = json.load(open(f"{KM}/round2/speaker_piper/scripts/ids2.json")); key = {" ".join(map(str, b[2:])): s for s, b in ids.items()}
def sid_flag(p):
    for fl in ("250", "249"):
        if f" {fl} " in p:
            r = p.split(f" {fl} ", 1)[1]; return key.get(r[2:] if r.startswith("0 ") else r), fl
    return None, None
act = {}
for f in glob.glob(f"{D}/cleanvowY/map*.tsv"):
    for l in open(f): t = l.rstrip("\n").split("\t"); act[t[0]] = t[2]
stops = {}
if os.path.exists(f"{D}/strictY/stops.tsv"):
    for l in open(f"{D}/strictY/stops.tsv"): t = l.rstrip("\n").split("\t"); stops[t[0]] = (t[2], t[3])
cuts = {}
if os.path.exists(f"{D}/strictY/cuts.tsv"):
    for l in open(f"{D}/strictY/cuts.tsv"): t = l.rstrip("\n").split("\t"); cuts[t[0]] = t[2]
def grade(f, sid):
    """clean = no vowel heard and the target heard (or cut + re-checked); weak = no vowel heard, target not named; dirty = vowel heard after the target."""
    a = act.get(f) or act.get("cut_" + f[3:] if f.startswith("cp_") else "")
    if f.startswith("cv2_") or a in ("keep", "keep_cv", "cutclean", "cut"): return "clean"
    if f.startswith("cv") and a is None: return "clean"       # cvN_* files: cut + verified by cleanvow10
    if a in ("keep_nocons", "cutnocons"): return "weak"
    if f in stops: v, t = stops[f]; return "dirty" if v == "vowel" else ("clean" if t == "target" else "weak")
    return "weak"
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_Y6.csv")]; keep, cnt = [], collections.defaultdict(collections.Counter); cons250 = collections.defaultdict(list)
for i, l in enumerate(rows):
    f, spk, p = l.split("|"); sid, fl = sid_flag(p)
    if fl == "250" and sid in CONS: g = grade(f, sid); cons250[sid].append((i, g, f)); cnt[sid][g] += 1
drop = set(); table = {}
for sid, L in cons250.items():
    clean = [x for x in L if x[1] == "clean"]; weak = [x for x in L if x[1] == "weak"]; dirty = [x for x in L if x[1] == "dirty"]
    d = set()
    if len(clean) >= NOCONS_FLOOR: d |= {x[0] for x in weak}
    rest = [x for x in L if x[0] not in d and x[1] != "dirty"]
    floor = MIN_KEEP_STOP if sid.startswith("stop") or sid == "digraph-ch" else MIN_KEEP
    if len(rest) < floor: rest = rest + sorted([x for x in dirty], key=lambda x: x[2])[:floor - len(rest)]; d |= {x[0] for x in L if x[1] == "dirty"} - {x[0] for x in rest}
    else: d |= {x[0] for x in dirty}
    drop |= d; table[sid] = (len(L), len(clean), len(weak), len(dirty), len(L) - len(d))
out = [l for i, l in enumerate(rows) if i not in drop]
# re-cut weak-sound VCTK cuts -> flag-250 rows (cq_), the speaker/ids come from the original flag-249 row
allrows = {}
for l in open(f"{D}/metadata_Y.csv"):
    t = l.rstrip("\n").split("|"); allrows[t[0]] = t
added = collections.Counter()
for f, v in sorted(cuts.items()):
    if v != "cut" or f not in allrows: continue
    _, spk, p = allrows[f]; sid, fl = sid_flag(p)
    if sid not in WEAK or not os.path.exists(f"{D}/strictY/wavs/cq_{f}"): continue
    g = f"cq_{f}"
    if not os.path.lexists(f"{W}/{g}"): os.symlink(f"{D}/strictY/wavs/cq_{f}", f"{W}/{g}")
    out.append(f"{g}|{spk}|{p.replace(' 249 ', ' 250 ', 1)}"); added[sid] += 1
open(f"{D}/metadata_Ys.csv", "w").write("\n".join(out) + "\n")
print("%-18s %5s %5s %5s %5s -> %5s  (+cq re-cut)" % ("sound", "Y6", "clean", "nocon", "dirty", "Ys")); [print("%-18s %5d %5d %5d %5d -> %5d  +%d" % ((s,) + table[s] + (added[s],))) for s in sorted(table)]
print("Y6 rows", len(rows), "dropped", len(drop), "added cq", sum(added.values()), "-> Ys rows", len(out))
# Yw: weak sounds oversampled
pool = collections.defaultdict(list)
for l in out:
    f, spk, p = l.split("|"); sid, fl = sid_flag(p)
    if fl == "250" and sid in WEAK and (f.startswith("cq_") or grade(f, sid) == "clean"): pool[sid].append(l)
poolw = collections.defaultdict(list)
for l in out:
    f, spk, p = l.split("|"); sid, fl = sid_flag(p)
    if fl == "250" and sid in WEAK and grade(f, sid) == "weak": poolw[sid].append(l)
for sid in WEAK:
    if len(pool[sid]) < POOL_MIN: pool[sid] += poolw[sid][:max(0, POOL_MIN * 2 - len(pool[sid]))]   # too few proven-clean clips (e.g. th-quiet: the recogniser never names it): add no-vowel-heard clips so a handful of clips is not repeated x8
extra = []; info = {}
for sid in WEAK:
    P = pool[sid]
    if not P: continue
    copies = min(WEAK_MAXCOPY, max(1, -(-WEAK_TARGET // len(P)))) - 1; info[sid] = (len(P), copies + 1)
    for c in range(1, copies + 1):
        for l in P:
            f, spk, p = l.split("|"); g = f"w{c}_{f}"
            if not os.path.lexists(f"{W}/{g}"): os.symlink(os.path.realpath(f"{W}/{f}"), f"{W}/{g}")
            extra.append(f"{g}|{spk}|{p}")
open(f"{D}/metadata_Yw.csv", "w").write("\n".join(out + extra) + "\n")
print("Yw weak pools (clean clips, total copies):", info, "extra rows", len(extra), "-> Yw rows", len(out) + len(extra))
