"""Gauntlet F selection. NAT = mean z-score vs the HUMAN clips of UTMOS, spectral flux, periodicity and (-) F0 instability (z clipped at +-2.5; validated on human vs live, see RUNLOG); a take must also not lower UTMOS by more than .05.
Gate (consonants): cheap gate in stage A (lv-60 phones, tf5) + held-out tail-vowel (xlsr, timit) no worse than the live take (+.05). Pick max NAT; switch only if NAT >= live NAT + MARGIN, else keep live.
usage: bake5_select.py [MARGIN=0.3] [--exclude sid,..]   -> res/bake5/sel.json ; res/bake5/final_p228/best_clean/*.wav + best_clean.json"""
import sys, os, glob, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake5_lib import *
try: MARGIN = float(sys.argv[1])
except Exception: MARGIN = 0.3
EXCL = sys.argv[sys.argv.index("--exclude") + 1].split(",") if "--exclude" in sys.argv else []
EXP = set("cons-m cons-n digraph-ng cons-l cons-r cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-zh digraph-th-voiced cons-y cons-w cons-h extra-qu stop-p stop-b stop-t stop-d stop-ck stop-g stop-j digraph-ch".split())
ref = json.load(open(f"{B5}/scored_ref.json")); H = [r for L in ref["human"].values() for r in L]
KEYS = (("mos", 1), ("flux", 1), ("per", 1), ("f0cv", -1)); ST = {k: (np.mean([r[k] for r in H if r.get(k) is not None]), np.std([r[k] for r in H if r.get(k) is not None]) + 1e-9) for k, _ in KEYS}
def nat(r): 
    z = [float(np.clip(s * (r[k] - ST[k][0]) / ST[k][1], -2.5, 2.5)) for k, s in KEYS if r.get(k) is not None]; return float(np.mean(z)) if z else -9
def auc(a, b): return float(np.mean([[x > y for y in b] for x in a]))
if __name__ == "__main__":
    hn = [nat(r) for r in H]; ln = [nat(v) for v in ref["live"].values()]
    print("NAT human mean %.2f live mean %.2f AUC human>live %.3f" % (np.mean(hn), np.mean(ln), auc(hn, ln)))
    for k, s in KEYS: print(" ", k, "AUC", round(auc([s * r[k] for r in H if r.get(k) is not None], [s * v[k] for v in ref["live"].values() if v.get(k) is not None]), 3))
    P = {}
    for f in glob.glob(f"{B5}/pool/*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            if r.get("pass"): P[r["id"]] = r
    sc = {}
    for l in open(f"{B5}/scored.jsonl"): r = json.loads(l); sc[r["id"]] = r
    liv = json.load(open(f"{LIVE}/best_clean.json")); sel = {}; out = f"{B5}/final_p228"; shutil.rmtree(out, ignore_errors=True); os.makedirs(f"{out}/best_clean"); bc = {}; changed = []
    for sid in liv:
        L = ref["live"][sid]; ln_ = nat(L); best = None
        if sid not in EXCL:
            for id_, s in sc.items():
                if s["sid"] != sid or id_ not in P: continue
                if sid in EXP and (s["vt_x"] > L["vt_x"] + 0.05 or s["vt_t"] > L["vt_t"] + 0.05): continue
                if s["mos"] < L["mos"] - 0.05: continue     # UTMOS must not drop
                n = nat(s)
                if best is None or n > best[0]: best = (n, id_)
        if best and best[0] >= ln_ + MARGIN:
            r = P[best[1]]; s = sc[best[1]]; shutil.copy(f"{B5}/pool/{r['wav']}", f"{out}/best_clean/{sid}.wav"); changed.append(sid)
            bc[sid] = {"v6": None, "t5": r["t5"], "target_dur": r["dur"], "noise_scale": r["ns"], "noise_w": r["nw"], "draw": r["draw"], "seed": r["seed"], "length_scale": r["ls"], "source": r["model"] + "_vctk_p228", "bake5": True,
                       "nat": round(best[0], 3), "live_nat": round(ln_, 3), "mos": round(s["mos"], 3), "live_mos": round(L["mos"], 3), "pool_mode": r["mode"], "wav_from": r["wav"]}
            sel[sid] = {"new": best[1], "nat": best[0], "live_nat": ln_}
        else:
            shutil.copy(f"{LIVE}/best_clean/{sid}.wav", f"{out}/best_clean/{sid}.wav"); bc[sid] = {**liv[sid], "bake5": False, "nat": round(ln_, 3)}
    json.dump(bc, open(f"{out}/best_clean.json", "w"), indent=1); json.dump(sel, open(f"{B5}/sel.json", "w"), indent=1)
    print("changed", len(changed), "of", len(liv), ":", changed)
