"""print markdown tables for RESULTS.md from preds/calib_*.json (+ preds/*.metrics.json from metrics7.py).  python -I report7.py NAME[:label] ..."""
import os, sys, json
V7 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = lambda n: json.load(open(os.path.join(V7, "preds", f"calib_{n}.json")))
f = lambda v: "-" if v is None else f"{v*100:.0f}"
ns = [a.split(":") + [a.split(":")[0]] for a in sys.argv[1:]]; ns = [(a[0], a[1]) for a in ns]
print("### calibrated (M3 = per-sound + per-condition, nominal x chosen by cross-validation on validation speakers): accept of correct / wrong accepted (macro of 5 wrong types)\n")
print("| model | T1c clean | T1c phone-sim | Chaski held-out (LOSO) | NNCES child test | top-1 T1c / Chaski / child |\n|---|---|---|---|---|---|")
for n, lab in ns:
    R = P(n); m = R["methods"]["M3"]; g = lambda k: f"{f(m[k]['accept_correct'])} / {f(m[k]['wrong_accept_macro'])}" if k in m else "-"
    t = R["top1"]; print(f"| {lab} | {g('T1c_clean')} | {g('T1c_phone_sim')} | {g('chaski_heldout_LOSO')} | {g('nn_children_test')} | {f(t['T1c_clean'])} / {f(t['chaski'])} / {f(t['nn_children'])} |")
print("\n### ablation of the calibration method (accept correct / wrong accepted)\n")
print("| model | method | T1c clean | T1c phone-sim | Chaski LOSO | NNCES child |\n|---|---|---|---|---|---|")
for n, lab in ns:
    R = P(n)
    for mm in ("M0", "M1", "M2", "M3"):
        m = R["methods"][mm]; g = lambda k: f"{f(m[k]['accept_correct'])} / {f(m[k]['wrong_accept_macro'])}" if k in m else "-"
        print(f"| {lab} | {mm} (x*={m['nominal_x']}) | {g('T1c_clean')} | {g('T1c_phone_sim')} | {g('chaski_heldout_LOSO')} | {g('nn_children_test')} |")
for tgt in (10, 5):
    print(f"\n### three-way at target {tgt}% (correct / not sure / wrong): rate on CORRECT clips, then on WRONG clips (mean of the 5 wrong types)\n")
    print("| model | set | correct clips: correct | not sure | wrong | wrong clips: called correct | not sure | called wrong |\n|---|---|---|---|---|---|---|---|")
    for n, lab in ns:
        R = P(n)[f"three_way_M3_x{tgt}"]
        for k, d in R.items():
            c = d["correct_clips"]; w = d["wrong_clips_by_type"]; mean = lambda key: sum(v[key] for v in w.values()) / max(len(w), 1)
            print(f"| {lab} | {k} | {f(c['correct'])} | {f(c['not_sure'])} | {f(c['wrong'])} | {f(mean('correct'))} | {f(mean('not_sure'))} | {f(mean('wrong'))} |")
print("\n### agreement with the owner's ear (188 round-4 speaker clips; correct 27 / close 126 / wrong 35): % accepted as correct, % called wrong\n")
print("| model | correct: accepted | close: accepted | wrong: accepted | correct: called wrong | close: called wrong | wrong: called wrong | AUC correct vs wrong | v6-style single threshold accepts correct/close/wrong |\n|---|---|---|---|---|---|---|---|---|")
for n, lab in ns:
    e = P(n)["ear_M3"]; m0 = e["M0_v6_style"]
    print(f"| {lab} | {f(e['correct']['accept'])} | {f(e['close']['accept'])} | {f(e['wrong']['accept'])} | {f(e['correct']['wrong_called'])} | {f(e['close']['wrong_called'])} | {f(e['wrong']['wrong_called'])} | {e['AUC_correct_vs_wrong']:.2f} | {f(m0['correct'])} / {f(m0['close'])} / {f(m0['wrong'])} |")
