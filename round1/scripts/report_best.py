"""Per-sound table for one set. usage (.venv-a): report_best.py RUN STEP SET  e.g. A step5500 A_step5500_tgt. Prints markdown."""
import sys, os, json, csv
R = os.path.expanduser("~/kamal/phonics-model/round1"); run, step, setn = sys.argv[1:4]; kind = setn.rsplit("_", 1)[1]
rows = [json.loads(l) for l in open(f"{R}/scores/r1/scores_all.jsonl")]
S = {r["sid"]: r for r in rows if r["set"] == setn}; REAL = {r["sid"]: r for r in rows if r["set"] == "REAL"}; UN = {r["sid"]: r for r in rows if r["set"] == "untuned_" + kind}
sj = json.load(open(f"{R}/synth/{run}/{step}/synth.json")); gj = json.load(open(f"{R}/synth/{run}/{step}/{kind}/gates.json"))["rows"]
inv = {r["sid"]: r for r in csv.DictReader(open(os.path.expanduser("~/kamal/phonics-model/inventory/en.tsv")), delimiter="\t")}
print("| sound | IPA | class | length s | target s | critic top-1 | rank | p(intended) | real p | untuned p | failed gates |\n|---|---|---|---|---|---|---|---|---|---|---|")
worst = []
for sid in inv:
    r = S[sid]; d = sj["rows"][sid]["dur_" + ("tgt" if kind == "tgt" else "1.0")]; fails = [x["gate"].split(" ", 1)[1] if " " in x["gate"] else x["gate"] for x in gj[sid] if x["passed"] is False]
    print(f"| {sid} | {inv[sid]['ipa_uk']} | {inv[sid]['class']} | {d:.2f} | {inv[sid]['target_ms']} ms | {'yes' if r['rank_intended'] == 1 else 'no'} | {r['rank_intended']} | {r['p_intended']:.2f} | {REAL[sid]['p_intended']:.2f} | {UN[sid]['p_intended']:.2f} | {', '.join(fails) or '-'} |")
    worst.append((r["p_intended"] - 0.05 * (len(fails)) , sid, r["p_intended"], len(fails), r["rank_intended"]))
print("\nWORST10 (lowest p(intended) minus 0.05 per failed gate):", ", ".join(f"{s}(p={p:.2f},rank {k},{f} gate fails)" for _, s, p, f, k in sorted(worst)[:10]))
