"""Pass counts per class / sound / voice / model + sounds with no passing take. Writes summary.json."""
import json, collections, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ids import *
M = [json.loads(l) for l in open("manifest.jsonl")]
def agg(keyf, rows=M):
    d = collections.defaultdict(lambda: [0, 0])
    for r in rows: k = keyf(r); d[k][1] += 1; d[k][0] += r["machine_pass"]
    return {str(k): f"{a}/{b}" for k, (a, b) in sorted(d.items())}
out = {"total": len(M), "pass": sum(r["machine_pass"] for r in M)}
out["by_class"] = agg(lambda r: CLASS.get(r["sound_spk"], "stop") if r["sound_spk"] else "ng-k")
out["by_model"] = agg(lambda r: r["model"]); out["by_voice"] = agg(lambda r: r["target_voice"]["voice"]); out["by_origin"] = agg(lambda r: r["source"]["origin"])
out["by_sound"] = agg(lambda r: r["sound_spk"] or "ng-k")
chk = collections.Counter()
for r in M:
    c = r["machine_checks"]
    for k in ("dur_ok", "clip_ok", "hnr_ok", "voicing_ok"): chk[k + "_fail"] += (not c[k])
    chk["v6_fail"] += (c["v6_ok"] is False)
out["check_failures"] = dict(chk)
out["no_pass_any_voice"] = sorted(s for s in set(r["sound_spk"] or "ng-k" for r in M) if not any(r["machine_pass"] for r in M if (r["sound_spk"] or "ng-k") == s))
out["no_pass_SO_source"] = sorted(s for s in set(r["sound_spk"] or "ng-k" for r in M if r["source"]["origin"] == "sound_out") if not any(r["machine_pass"] for r in M if (r["sound_spk"] or "ng-k") == s and r["source"]["origin"] == "sound_out"))
out["weak_pass"] = {s: sum(r["machine_pass"] for r in M if r["sound_spk"] == s) for s in WEAK_SPK}
out["weak_voices_with_pass"] = {s: sorted({r["target_voice"]["voice"] for r in M if r["sound_spk"] == s and r["machine_pass"]}) for s in WEAK_SPK}
out["extra_models_weak_classes"] = agg(lambda r: (CLASS.get(r["sound_spk"]), r["model"]), [r for r in M if r["sound_spk"] in {"cons-f","cons-s","digraph-sh","digraph-th-quiet","cons-h","stop-p","stop-ck"}])
N = [r for r in M if r["model"] != "eqmatch"]
out["neural_or_shift_only"] = {"total": len(N), "pass": sum(r["machine_pass"] for r in N), "by_class": agg(lambda r: CLASS.get(r["sound_spk"], "stop") if r["sound_spk"] else "ng-k", N)}
NN = [r for r in M if r["voice_conversion"].startswith("neural")]
out["neural_only"] = {"total": len(NN), "pass": sum(r["machine_pass"] for r in NN), "by_class": agg(lambda r: CLASS.get(r["sound_spk"], "stop") if r["sound_spk"] else "ng-k", NN), "by_model": agg(lambda r: r["model"], NN)}
out["no_pass_neural_any_voice"] = sorted(s for s in set(r["sound_spk"] or "ng-k" for r in M) if not any(r["machine_pass"] for r in NN if (r["sound_spk"] or "ng-k") == s))
out["voices_passing_any_take"] = agg(lambda r: r["target_voice"]["voice"], [r for r in NN])
json.dump(out, open("summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
