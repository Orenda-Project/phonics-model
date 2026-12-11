"""Run gates v0 over the local reference clips and print counts (feeds eval/GATES-REPORT.md). Read-only on the audio.
  python eval/run_refs.py [--with-asr]
"""
import json, os, sys, glob
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gates

R = os.path.expanduser("~/Documents/free_work/sound-garden-refs")
asr = "--with-asr" in sys.argv
JUG = {"a": "short-a", "b": "stop-b", "c": "stop-ck", "d": "stop-d", "e": "short-e", "f": "cons-f", "g": "stop-g",
       "h": "cons-h", "i": "short-i", "j": "stop-j", "l": "cons-l", "m": "cons-m", "n": "cons-n", "o": "short-o",
       "p": "stop-p", "q": "extra-qu", "r": "cons-r", "s": "cons-s", "t": "stop-t", "u": "short-u", "w": "cons-w",
       "x": "extra-x", "y": "cons-y"}
HUM = {k.upper(): v for k, v in JUG.items() if k not in "jz"}
HUM["K"] = "stop-ck"
RC = {"air": "r-air", "a-long": "long-a", "ar": "r-ar", "a-short": "short-a", "b": "stop-b", "ch": "digraph-ch",
      "d": "stop-d", "ear": "r-ear", "e-long": "long-e", "er": "r-er", "e-short": "short-e", "f": "cons-f",
      "g": "stop-g", "h": "cons-h", "i-long": "long-i", "i-short": "short-i", "j": "stop-j", "k": "stop-ck",
      "l": "cons-l", "m": "cons-m", "ng": "digraph-ng", "n": "cons-n", "oi": "oi-oy", "o-long": "long-o",
      "oo-long": "long-oo", "oo-short": "short-oo", "or": "r-or", "o-short": "short-o", "ow": "ow-ou", "p": "stop-p",
      "qu": "extra-qu", "r": "cons-r", "schwa": "schwa", "sh": "digraph-sh", "s": "cons-s",
      "th": "digraph-th-quiet", "th_v": "digraph-th-voiced", "t": "stop-t", "u-long": "long-oo", "ure": "r-ure",
      "u-short": "short-u", "v": "cons-v", "w": "cons-w", "x": "extra-x", "y": "cons-y", "zh": "digraph-zh", "z": "cons-z"}


def run(folder, mapping):
    out = {}
    for k, sid in mapping.items():
        p = os.path.join(R, folder, k + ".mp3")
        if os.path.exists(p):
            out[k] = gates.run_gates(p, sid, with_asr=asr)
    return out


def summary(name, res, list_files=True):
    c = Counter()
    for r in res.values():
        for x in r:
            if x["passed"] is False:
                c[x["gate"]] += 1
    anyfail = sum(1 for r in res.values() if gates.verdict(r))
    print(f"\n## {name}: {len(res)} clips, {anyfail} fail at least one gate")
    for gname, n in sorted(c.items()):
        print(f"  {gname}: {n}")
    if list_files:
        for k, r in res.items():
            print(f"  {k}: {gates.verdict(r) or '-'}")


if __name__ == "__main__":
    j = run("jugnu-baseline/clips", JUG)
    summary("jugnu", j)
    # wrong = FINDINGS.md: schwa-tail spellings ('uh' on a consonant) or longer than ReadingCraft (scores.json, jugnu_s > 1.5 x rc_s)
    sc = json.load(open(os.path.join(R, "jugnu-baseline/scores.json")))
    schwa = {x["letter"] for x in sc if x["say"].endswith("uh") and x["letter"] != "u"}
    long_ = {x["letter"] for x in sc if x["jugnu_s"] > 1.5 * x["rc_s"]}
    wrong = schwa | long_
    caught = {k for k in wrong if gates.verdict(j[k])}
    print(f"\njugnu wrong set: schwa-tail {sorted(schwa)} | too long {sorted(long_)} | union {len(wrong)}")
    print(f"caught by at least one gate: {len(caught)}/{len(wrong)}  missed: {sorted(wrong - caught)}")
    summary("human-ak2", run("human-ak2", HUM))
    summary("readingcraft", run("readingcraft-local", RC), list_files=False)
    # night-run takes: voices/<accent>/<sound id>/<n>.mp3, folder name = sound id (manifest.json lists model per n).
    # No verdicts exist for them, so only fail counts are reported.
    for acc in ("uk", "us"):
        res, base = {}, os.path.join(R, "phonics-studio-local/voices", acc)
        for sid in sorted(os.listdir(base)):
            for f in sorted(glob.glob(os.path.join(base, sid, "*.mp3"))):
                res[(sid, os.path.basename(f))] = gates.run_gates(f, sid)
        summary(f"night-run {acc}", res, list_files=False)
        per = Counter(k[0] for k, r in res.items() if not gates.verdict(r))
        print(f"  clips passing every gate that ran: {sum(per.values())}; sounds with at least one such clip: {len(per)}/46")
