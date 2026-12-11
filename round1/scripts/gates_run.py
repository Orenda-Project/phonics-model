"""Run eval/gates.py measurements on every synthesized sound dir. usage (.venv-a, cwd round1/critic_v2): gates_run.py DIR... -> DIR/gates.json
Counts per gate pass/fail over the 47 sounds; 'ls1.0' and 'tgt' are separate dirs."""
import sys, os, json, glob, collections, re
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round1/critic_v2/_repo/eval"))
import gates
for d in sys.argv[1:]:
    rows = {}
    for f in sorted(glob.glob(d + "/*.wav")):
        sid = re.sub(r"_(ls1\.0|tgt|val)$", "", os.path.basename(f)[:-4])
        try: rows[sid] = [{k: r[k] for k in ("gate", "passed", "value")} for r in gates.run_gates(f, sid, with_asr=False)]
        except Exception as e: rows[sid] = [{"gate": "error", "passed": False, "value": str(e)[:80]}]
    cnt = collections.defaultdict(lambda: [0, 0])
    for v in rows.values():
        for r in v:
            if r["passed"] is not None: cnt[r["gate"]][0 if r["passed"] else 1] += 1
    all_pass = sum(1 for v in rows.values() if not [r for r in v if r["passed"] is False])
    json.dump({"rows": rows, "pass_fail": cnt, "all_pass": all_pass, "n": len(rows)}, open(d + "/gates.json", "w"), indent=1)
    print(d, "n", len(rows), "all gates pass", all_pass, {k: v for k, v in cnt.items()})
