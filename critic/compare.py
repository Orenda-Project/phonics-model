"""The gauntlet metric (blind A/B by classifier). REJECTOR / progress meter only, never approval.

  python critic/compare.py --model M/ --real real_heldout.jsonl --gen NAME=dir_or_manifest [--gen NAME2=...] --out report/

Definition. For a set of GENERATED clips and a set of HELD-OUT REAL clips (not used to train M, ideally other speakers) covering the same sounds:
 1. all clips of all sets are pooled, shuffled and scored in ONE call (the classifier is never told which set a clip came from);
 2. per sound and per set: top-1 and top-3 accuracy of the intended sound, mean probability of the intended sound;
 3. gap per sound = mean p_intended(real) - mean p_intended(generated). Sounds are listed worst first (largest gap, generated recognised worse than real);
    a negative gap (generated recognised better than real) is listed last;
 4. letter-name count per set (Whisper base.en flag from eval/gates.py).
Only sounds the model knows (and that appear in both sets) count. Passing is NOT approval: it only means the critic cannot tell ours from real.
"""
import argparse, json, os, sys, random
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from critic_lib import *
from features import all_sids
from score import score_items


def load_set(spec, sids):
    name, _, p = spec.partition("=")
    return name, items_from(p, sids)


def summarize(res, shared):
    per = defaultdict(list)
    for r in res:
        if r["sid"] in shared:
            per[r["sid"]].append(r)
    tab = {}
    for s, rs in per.items():
        tab[s] = {"n": len(rs), "top1": float(np.mean([x["rank_intended"] == 1 for x in rs])),
                  "top3": float(np.mean([x["rank_intended"] <= 3 for x in rs])),
                  "p_intended": float(np.mean([x["p_intended"] for x in rs])),
                  "cos_dist": float(np.nanmean([x["cos_dist_nearest_real"] if x["cos_dist_nearest_real"] is not None else np.nan for x in rs])) if any(x["cos_dist_nearest_real"] is not None for x in rs) else None}
    allr = [r for rs in per.values() for r in rs]
    tot = {"n": len(allr), "top1": float(np.mean([x["rank_intended"] == 1 for x in allr])) if allr else None,
           "top3": float(np.mean([x["rank_intended"] <= 3 for x in allr])) if allr else None,
           "p_intended": float(np.mean([x["p_intended"] for x in allr])) if allr else None,
           "letter_name": int(sum(1 for r in res if r["letter_name"] is True)), "letter_name_checked": int(sum(1 for r in res if r["letter_name"] is not None)),
           "mean_cos_dist": float(np.mean([x["cos_dist_nearest_real"] for x in allr if x["cos_dist_nearest_real"] is not None])) if allr else None}
    return tab, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--real", required=True, help="held-out real clips (manifest or dir)")
    ap.add_argument("--gen", nargs="+", required=True, help="NAME=dir_or_manifest, one or more generated/negative sets")
    ap.add_argument("--exclude-sids", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-asr", action="store_true")
    a = ap.parse_args()
    sids = all_sids()
    sets = {"REAL": items_from(a.real, sids)}
    for g in a.gen:
        n, it = load_set(g, sids)
        sets[n] = it
    pool = []
    for n, its in sets.items():
        for it in its:
            if it.get("sid") and it["sid"] not in a.exclude_sids:
                pool.append((n, it))
    random.Random(0).shuffle(pool)  # blind: order carries no set information, and score_items never sees the set name
    res = score_items(a.model, [dict(it) for _, it in pool], asr=not a.no_asr)
    by = defaultdict(list)
    for (n, _), r in zip(pool, res):
        by[n].append(r)
    cfg, clf, _ = load_model(a.model)
    known = set(clf.classes_)
    shared = known & {r["sid"] for r in by["REAL"]}
    for n in by:
        shared &= {r["sid"] for r in by[n]}
    shared = sorted(shared)
    tabs, tots = {}, {}
    for n in by:
        tabs[n], tots[n] = summarize(by[n], set(shared))
    out = {"model": a.model, "shared_sounds": shared, "n_shared": len(shared),
           "not_scored": sorted({r["sid"] for n in by for r in by[n]} - set(shared)), "totals": tots, "per_class": tabs, "worse_than_real": {}}
    for n in by:
        if n == "REAL":
            continue
        gaps = [(s, tabs["REAL"][s]["p_intended"] - tabs[n][s]["p_intended"], tabs["REAL"][s]["top1"], tabs[n][s]["top1"]) for s in shared]
        out["worse_than_real"][n] = [{"sid": s, "gap_p": round(gp, 4), "real_top1": rt, "gen_top1": gt} for s, gp, rt, gt in sorted(gaps, key=lambda x: -x[1])]
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "compare.json"), "w"), indent=1)
    with open(os.path.join(a.out, "scores_all.jsonl"), "w") as f:
        for n in by:
            for r in by[n]:
                f.write(json.dumps({"set": n, **r}, ensure_ascii=False) + "\n")
    names = list(by)
    print(f"model {a.model}: {len(shared)} shared sounds")
    print(f"{'set':14s}{'n':>5s}{'top1':>8s}{'top3':>8s}{'mean p':>9s}{'cosdist':>9s}{'letter-name':>13s}")
    for n in names:
        t = tots[n]
        print(f"{n:14s}{t['n']:5d}{t['top1']:8.3f}{t['top3']:8.3f}{t['p_intended']:9.3f}{(t['mean_cos_dist'] or float('nan')):9.3f}{t['letter_name']:>6d}/{t['letter_name_checked']}")
    print("\nper sound (top1 of each set; p_intended):")
    print(f"{'sound':18s}" + "".join(f"{n:>22s}" for n in names))
    for s in shared:
        print(f"{s:18s}" + "".join(f"{tabs[n][s]['top1']:>10.2f} p={tabs[n][s]['p_intended']:<7.3f}" for n in names))
    for n, lst in out["worse_than_real"].items():
        print(f"\n{n}: recognised worse than real, worst first (gap in mean p_intended):")
        print("  " + ", ".join(f"{x['sid']}({x['gap_p']:+.2f})" for x in lst))


if __name__ == "__main__":
    main()
