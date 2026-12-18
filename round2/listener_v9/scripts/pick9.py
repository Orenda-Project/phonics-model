"""Pick the best on-device listener among F, X1 and every v9 run (3 MB and 5 MB files) and write the winner's export dir to listener_v9/BEST_LISTENER.txt.
Rule (coordinator, 2026-12-17): calibrated M3 T1c-clean accept with wrong-accept <= 10%; scores within 1 point tie and are broken by NNCES children accept, then the ear set (correct accepted).
usage: python -I pick9.py"""
import os, json, glob, time
K = os.path.expanduser("~/kamal/phonics-model/round2"); V7 = K + "/listener_v7"; V9 = K + "/listener_v9"
EXP = {"F": V7 + "/work/expF", "X1": V7 + "/work/expX1"}
names = ["F", "X1"] + sorted(os.path.basename(p) for p in glob.glob(V9 + "/export/*") if os.path.isdir(p))
rows = []
for n in names:
    d = EXP.get(n) or f"{V9}/export/{n}"
    for sz in ("3mb", "5mb", "10mb", "20mb"):
        c = f"{V7}/preds/calib_{n}_{sz}.json"; f = f"{d}/listener_v7_tiny_{sz}.onnx"
        if not (os.path.exists(c) and os.path.exists(f)): continue
        j = json.load(open(c)); m = j["methods"]["M3"]; t = m["T1c_clean"]
        rows.append(dict(run=n, size=sz, dir=d, file=f, t1c_acc=t["accept_correct"], t1c_wa=t["wrong_accept_macro"], kids=m["nn_children_test"]["accept_correct"], kids_wa=m["nn_children_test"]["wrong_accept_macro"],
                         chk=m["chaski_heldout_LOSO"]["accept_correct"], chk_wa=m["chaski_heldout_LOSO"]["wrong_accept_macro"], phone=m["T1c_phone_sim"]["accept_correct"], ear=j["ear_M3"]["correct"]["accept"], ear_wrong=j["ear_M3"]["wrong"]["accept"], mb=round(os.path.getsize(f) / 1e6, 2)))
ok = [r for r in rows if r["t1c_wa"] <= 0.10]
top = max(r["t1c_acc"] for r in ok); tied = [r for r in ok if top - r["t1c_acc"] < 0.01 + 1e-9]
best = max(tied, key=lambda r: (round(r["kids"], 3), round(r["ear"], 3), r["t1c_acc"]))
pc = lambda x: f"{100*x:.0f}"
with open(V9 + "/BEST_LISTENER.txt", "w") as f:
    f.write(f"{best['dir']}\n# written {time.strftime('%Y-%m-%d %H:%M:%S')} by pick9.py\n# winner: {best['run']} {best['size']}  file {best['file']}  ({best['mb']} MB)\n")
    f.write(f"# winner scores accept/wrong %: T1c {pc(best['t1c_acc'])}/{pc(best['t1c_wa'])}  phone-sim {pc(best['phone'])}  children {pc(best['kids'])}/{pc(best['kids_wa'])}  Chaski {pc(best['chk'])}/{pc(best['chk_wa'])}  ear-correct accepted {pc(best['ear'])} (ear-wrong accepted {pc(best['ear_wrong'])})\n# all candidates (T1c accept/wrong, children, ear-correct):\n")
    for r in sorted(rows, key=lambda r: -r["t1c_acc"]): f.write(f"#   {r['run']:10s} {r['size']}  T1c {pc(r['t1c_acc'])}/{pc(r['t1c_wa'])}{'' if r['t1c_wa']<=0.10 else ' (over 10%)'}  kids {pc(r['kids'])}  ear {pc(r['ear'])}\n")
print(open(V9 + "/BEST_LISTENER.txt").read())
