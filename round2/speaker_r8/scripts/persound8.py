"""Per-sound table: listener v6 p(intended sound) and verifier-ok for chosen sets, for the sounds the owner marked WRONG in his round 4 review (any model), plus the rest summarised. MACHINE numbers.
 python -I persound8.py set1 set2 ...    (reads res/s6_<set>.jsonl)"""
import json, os, sys
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r8/res"); EAR = json.load(open(f"{H}/speaker_r4_review_2026-12-12.json"))["rows"]
bad = {}
for e in EAR:
    if e["verdict"] == "wrong": bad.setdefault(e["sid"], set()).add(e["model"])
sets = sys.argv[1:]; S = {k: {r["sid"]: r for r in map(json.loads, open(f"{H}/s6_{k}.jsonl"))} for k in sets}
print("| sound (owner marked wrong in r4: models) | " + " | ".join(sets) + " |\n|---|" + "---|" * len(sets))
for sid in sorted(bad):
    print(f"| {sid} ({', '.join(sorted(bad[sid]))}) | " + " | ".join(f"{S[k][sid]['v6_p']:.2f} / {'ok' if S[k][sid]['v6_ok'] else '-'} / {S[k][sid]['v6_top1']}" for k in sets) + " |")
