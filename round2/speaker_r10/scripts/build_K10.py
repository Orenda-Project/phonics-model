"""Mix K = J rows (speaker order preserved) + augmented copies of the new real clips + modest VCTK cuts (flag 249 'cut', if approved file exists), per-sound floor.
usage (.venv-a): build_K10.py   -> data/mix/metadata_K.csv and prints counts. Tier: INTERNAL (vc_aug, harvest)."""
import os, sys, csv, collections, json, random, subprocess
R = os.path.expanduser("~/kamal/phonics-model"); D = f"{R}/round2/speaker_r10/data/mix"; random.seed(0)
ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); inv = {" ".join(map(str, [v[0], v[1], 250, 0] + v[2:])): k for k, v in ids.items()}
J = [l.rstrip("\n") for l in open(f"{D}/metadata_J.csv") if l.strip()]
seen = []; first = []
for l in J:
    s = l.split("|")[1]
    if s not in seen: seen.append(s); first.append(l)
new = {}
for fn in ("metadata_vcaug.csv", "metadata_harv.csv"):
    for l in open(f"{D}/{fn}"):
        l = l.strip()
        if l: new.setdefault(l.split("|")[0], l)
open(f"{D}/metadata_newreal.csv", "w").write("\n".join(new.values()) + "\n")
os.makedirs(f"{D}/aug_new", exist_ok=True)
subprocess.run([f"{R}/.venv-a/bin/python", f"{R}/round2/speaker_r10/scripts/augment10.py", f"{D}/metadata_newreal.csv", f"{D}/aug_new", "20", "2"], check=True)
for f in os.listdir(f"{D}/aug_new/wavs"):
    if not os.path.exists(f"{D}/wavs/{f}"): os.symlink(f"{D}/aug_new/wavs/{f}", f"{D}/wavs/{f}")
aug = [l.strip() for l in open(f"{D}/aug_new/metadata_aug_new.csv") if l.strip()]
cuts = []; cf = f"{R}/round2/vctk_cuts/metadata_cuts_approved.csv"
if os.path.exists(cf):
    for l in open(cf):
        l = l.strip()
        if not l: continue
        f, s, p = l.split("|")[:3]; s = s if s.startswith("vctk_") else "vctk_" + s
        if s not in seen or not os.path.exists(f"{R}/round2/vctk_cuts/wavs/{f}"): continue   # only speakers already in the table
        p = p.replace(" 250 ", " 249 ", 1) if " 250 " in p else " ".join(p.split()[:2] + ["249", "0"] + p.split()[2:])
        cuts.append((f, s, p))
    for f, s, p in cuts:
        if not os.path.exists(f"{D}/wavs/cut_{f}"): os.symlink(f"{R}/round2/vctk_cuts/wavs/{f}", f"{D}/wavs/cut_{f}")
rows = first + J + aug
def snd(l): return inv.get(l.split("|")[2])
iso = [l for l in rows if snd(l)]; n_iso_nocut = len(iso)
cnt = collections.Counter(snd(l) for l in iso)
cutrows = [f"cut_{f}|{s}|{p}" for f, s, p in cuts]
cap = int(0.25 * (n_iso_nocut + len(cutrows)) / 0.75) if cutrows else 0
random.shuffle(cutrows); cutrows = cutrows[:cap]
rows += cutrows
FLOOR = 40; src = collections.defaultdict(list)
for l in iso: src[snd(l)].append(l)
pad = []
for sd, n in cnt.items():
    if n < FLOOR and src[sd]:
        while n < FLOOR: pad.append(random.choice(src[sd])); n += 1
rows += pad
open(f"{D}/metadata_K.csv", "w").write("\n".join(rows) + "\n")
vc = sum(1 for l in rows if l.split("|")[1].startswith("vctk_") and l.split("|")[0].startswith(("0", "p")))
print("rows", len(rows), "aug_new", len(aug), "cuts", len(cutrows), "floor pads", len(pad), "min per sound before pad", min(cnt.values()), sorted(cnt.items(), key=lambda x: x[1])[:5])
