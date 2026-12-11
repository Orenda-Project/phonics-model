"""Recompute settings.json from an existing sweep.json with the current grouping (no re-synthesis). usage: resettle.py NAME [ids.json]"""
import json, sys, os, csv, itertools, numpy as np
sys.argv += [""] * 0
SP = os.path.expanduser("~/kamal/phonics-model/round2/speaker_piper"); R = os.path.expanduser("~/kamal/phonics-model")
name = sys.argv[1]; ids = json.load(open(f"{SP}/scripts/{[x for x in sys.argv[2:] if not x.startswith('--')][0] if len([x for x in sys.argv[2:] if not x.startswith('--')]) else 'ids2.json'}"))
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
res = json.load(open(f"{SP}/out/{name}/sweep.json")); ref = json.load(open(f"{SP}/scripts/ref_diag1.json"))["summ"]
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"}
grp = lambda s: "unvoiced_fric" if s in UNV else inv[s]["class"]
NS = sorted({float(k.split("|")[0]) for k in res}); NW = sorted({float(k.split("|")[1]) for k in res})
st = {"class": {}, "ls": {}}
for c in sorted({grp(s) for s in ids}):
    ss = [s for s in ids if grp(s) == c]
    b = min(itertools.product(NS, NW), key=lambda p: np.mean([res[f"{p[0]}|{p[1]}|{s}"]["total"] for s in ss]))
    st["class"][c] = {"ns": b[0], "nw": b[1], "loss": float(np.mean([res[f"{b[0]}|{b[1]}|{s}"]["total"] for s in ss]))}
for s in ids:
    c = st["class"][grp(s)]; lo, hi = [float(x) for x in inv[s]["gate_band_s"].split("-")]
    st["ls"][s] = float(np.clip(np.clip(ref["train_converted"][s]["dur"], lo, hi) / max(res[f"{c['ns']}|{c['nw']}|{s}"]["m"]["dur"], 0.05), 0.5, 4.0))
PER = {"stop", "unvoiced_fric", "stop_like", "combo"}
if "--per-sound" in sys.argv:
    st["sound"] = {}
    for s in ids:
        if grp(s) in PER:
            b = min(itertools.product(NS, NW), key=lambda p: res[f"{p[0]}|{p[1]}|{s}"]["total"]); st["sound"][s] = {"ns": b[0], "nw": b[1]}
            st["ls"][s] = float(np.clip(np.clip(ref["train_converted"][s]["dur"], *[float(x) for x in inv[s]["gate_band_s"].split("-")]) / max(res[f"{b[0]}|{b[1]}|{s}"]["m"]["dur"], 0.05), 0.5, 4.0))
json.dump(st, open(f"{SP}/out/{name}/settings{'_ps' if '--per-sound' in sys.argv else ''}.json", "w"), indent=1); print({c: (v["ns"], v["nw"], round(v["loss"], 2)) for c, v in st["class"].items()})
