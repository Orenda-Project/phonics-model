"""rows for human VCTK cut-outs of the weak sounds (CC BY 4.0, ear-confirmed): up to 80 per sound -> res/bake4/feat/human_weak.jsonl (tail numbers of real humans)."""
import json, os
R = os.path.expanduser("~/kamal/phonics-model/round2"); S = f"{R}/speaker_r10"
WEAK = "digraph-ng digraph-zh digraph-th-quiet cons-s digraph-th-voiced stop-p stop-g".split(); cnt = {}; rows = []
for l in open(f"{R}/vctk_cuts/manifest_approved.jsonl"):
    r = json.loads(l)
    if r["sound"] not in WEAK or cnt.get(r["sound"], 0) >= 80: continue
    cnt[r["sound"]] = cnt.get(r["sound"], 0) + 1; rows.append({"id": "H|" + r["file"], "sid": r["sound"], "wav": f"{R}/vctk_cuts/wavs_approved/{r['file']}", "spk": r["speaker"]})
open(f"{S}/res/bake4/feat/human_weak.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows), cnt)
