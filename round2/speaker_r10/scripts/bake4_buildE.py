"""Targeted fine-tune data (gauntlet E, idea a). usage: bake4_buildE.py OUT_CSV WEAK_WEIGHT N_BASE [sound,sound..]
Rows: first occurrence of every speaker in metadata_Y6 order (keeps Piper's speaker_id_map identical to Yg9's), the ear-confirmed VCTK cut-outs (CC BY 4.0, vctk_cuts/metadata_cuts_approved.csv)
of the weak sounds x WEAK_WEIGHT, plus N_BASE random metadata_Y6 rows as regulariser. Never uses harvest / YouTube / ReadingCraft rows (only vctka_* cut files + the Y6 base)."""
import sys, random, os, re
R = os.path.expanduser("~/kamal/phonics-model/round2"); D = f"{R}/speaker_r10/data/mix"
out, ww, nb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); weak = (sys.argv[4] if len(sys.argv) > 4 else "digraph-ng,digraph-zh,digraph-th-quiet,digraph-th-voiced,cons-s,stop-p,stop-g").split(",")
y6 = [l.rstrip("\n") for l in open(f"{D}/metadata_Y6.csv")]; seen = {}; first = []
for l in y6:
    sp = l.split("|")[1]
    if sp not in seen: seen[sp] = 1; first.append(l)
cuts = [l.rstrip("\n") for l in open(f"{R}/vctk_cuts/metadata_cuts_approved.csv")]
wk = [l for l in cuts if any(re.match(rf"^vctka_{re.escape(s)}_\d+\.wav\|", l) for s in weak)]
random.seed(4); base = random.sample([l for l in y6 if not l.startswith("vctka_")], nb)
rows = first + wk * ww + base; random.shuffle(rows[len(first):])
wd = os.path.join(os.path.dirname(out), "wavsE"); os.makedirs(wd, exist_ok=True)   # symlink farm: the trainer takes one audio_dir
for l in rows:
    f = l.split("|")[0]; dst = f"{wd}/{f}"
    if os.path.lexists(dst): continue
    src = f"{R}/vctk_cuts/wavs_approved/{f}" if f.startswith("vctka_") else f"{D}/wavs/{f}"
    assert os.path.exists(src), src; os.symlink(src, dst)
open(out, "w").write("\n".join(rows) + "\n"); print(out, "first", len(first), "weak cuts", len(wk), "x", ww, "base", len(base), "total", len(rows))
