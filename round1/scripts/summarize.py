"""Per-checkpoint table from scores/r1/compare.json + gates txt. .venv-a. Prints markdown."""
import json, re, os
R = os.path.expanduser("~/kamal/phonics-model/round1")
c = json.load(open(f"{R}/scores/r1/compare.json")); T = c["totals"]
gt = {}
for l in open(f"{R}/scores/gates_r1.txt"):
    m = re.match(r".*/(?:synth/(\w+)/(step\d+|untuned)/(ls1\.0|tgt)|(val_wavs)|synth/untuned/untuned/(ls1\.0|tgt)) n 47 all gates pass (\d+) (\{.*\})", l)
    if m:
        d = eval(m.group(7), {"defaultdict": dict}) if False else None
        key = l.split(" n 47")[0].strip(); gt[key] = (int(m.group(6)), l[l.index("{"):])
def g(path):
    for k, v in gt.items():
        if k.endswith(path): return v
def lenpass(txt):
    m = re.search(r"'1 length': \[(\d+), (\d+)\]", txt); return int(m.group(1)) if m else None
def row(name, path):
    t = T[name]; gg = g(path)
    return f"| {name} | {t['top1']:.3f} | {t['top3']:.3f} | {t['p_intended']:.3f} | {t['mean_cos_dist']:.3f} | {gg[0] if gg else ''} | {lenpass(gg[1]) if gg else ''} |"
print("shared sounds", c["n_shared"])
print("| set | top1 | top3 | mean p | cos dist | gates all pass /47 | length gate pass /47 |\n|---|---|---|---|---|---|---|")
print(f"| REAL held-out | {T['REAL']['top1']:.3f} | {T['REAL']['top3']:.3f} | {T['REAL']['p_intended']:.3f} | {T['REAL']['mean_cos_dist']:.3f} | {g('val_wavs')[0]} | {lenpass(g('val_wavs')[1])} |")
for k in ("ls1.0", "tgt"): print(row(f"untuned_{k}", f"untuned/untuned/{k}"))
for run in "AB":
    for n in sorted([n for n in T if n.startswith(run + "_step")], key=lambda s: (int(re.search(r"step(\d+)", s).group(1)), s)):
        st = re.search(r"(step\d+)_(ls1\.0|tgt)", n); print(row(n, f"synth/{run}/{st.group(1)}/{st.group(2)}"))
