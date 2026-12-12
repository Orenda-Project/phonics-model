"""collect preds/*.metrics.json into markdown tables. python report6.py name:file ... (file = e.g. v4_big.p) """
import os, sys, json
V6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.join(V6, "preds")
f = lambda x: f"{x*100:.0f}"
ci = lambda d, k: f"{d[k]*100:.0f} ({d[k+'_ci'][0]*100:.0f}-{d[k+'_ci'][1]*100:.0f})"
rows = [a.split(":") for a in sys.argv[1:]]; R = {n: json.load(open(os.path.join(P, fn + ".metrics.json"))) for n, fn in rows}
print("| model | T1c top-1 (95%) | T1c top-3 | T1c accept-correct @10% / @5% | held-out children (Hillenbrand, real vowels) top-1 / accept@10 | held-out adults top-1 | speechocean child phones top-1 / top-3 |"); print("|---|---|---|---|---|---|---|")
for n, r in R.items(): print(f"| {n} | {ci(r['T1c'],'top1')} | {f(r['T1c']['top3'])} | {f(r['T1c']['ac@10'])} / {f(r['T1c']['ac@5'])} | {f(r['H_child']['top1'])} / {f(r['H_child']['ac@10'])} | {f(r['H_adult']['top1'])} | {f(r['child_phones']['top1'])} / {f(r['child_phones']['top3'])} |")
print(); print("Measured accept-wrong on TEST negatives at the validation-set thresholds (target 10% and 5%). LN = letter names, AV = sound + added vowel, NEAR = neighbour sound, ART = noise/artefact.")
print("| model | target | LN all | SoundScript | AV | NEAR | ART | macro of 4 | letter names rejected | clean clips flagged 'not clean' | artefacts flagged |"); print("|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in R.items():
    for x in (10, 5):
        g = lambda k: f(r["neg"][k][f"aw@{x}"])
        print(f"| {n} | {x}% | {g('LN_ALL')} | {g('test:N:ln_soundscript')} | {g('AV_ALL')} | {g('NEAR_ALL')} | {g('ART_ALL')} | {f(r[f'macro_aw@{x}'])} | {f(r[f'ln_reject@{x}'])} | {f(r['T1c']['flag_not_clean'])} / {f(r['H_child']['flag_not_clean'])} | {f(r['neg']['ART_ALL']['flagged_not_clean'])} |")
