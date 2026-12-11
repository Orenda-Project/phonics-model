"""Pairs for the trial: converted clip (trial/<mode>/<voice>/) vs its real source clip (refdata)."""
import json, os, sys
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H = os.path.abspath(os.path.join(V, ".."))
out = []
for mode in sys.argv[1:]:
    for l in open(os.path.join(V, "trial", f"manifest_{mode}.jsonl")):
        r = json.loads(l)
        out.append({"id": f"{os.path.splitext(os.path.basename(r['src_clip']))[0]}_{r['src_source'][:2]}__{mode}_{r['spk'][3:]}", "take": 0, "sid": r["sid"], "origin": "rc" if r["src_source"] == "readingcraft" else "human",
                    "model": f"{r['model']} / {r['spk'][3:]}", "voice": r["spk"][3:], "src": os.path.join(H, "refdata", r["src_clip"]), "conv": os.path.join(V, r["path"])})
with open(os.path.join(V, "work", "pairs_trial_" + "_".join(sys.argv[1:]) + ".jsonl"), "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(len(out))
