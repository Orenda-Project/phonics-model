"""Which machine measures agree with the owner's ear labels of round 4 (188 rows)? Spearman rho with verdict (wrong 0, close 1, correct 2) and with the 'robotic' tick. usage: corr_ear.py"""
import json, numpy as np, sys
from scipy.stats import spearmanr
H = "res"; rv = json.load(open(f"{H}/speaker_r4_review_2026-12-12.json"))["rows"]
M = {(json.loads(l)["row"], json.loads(l)["sid"]): json.loads(l) for l in open(f"{H}/m_r4rev.jsonl")}
S = {(json.loads(l)["row"], json.loads(l)["sid"]): json.loads(l) for l in open(f"{H}/s_r4rev.jsonl")}
rows = []
for r in rv:
    k = ("r4_" + r["model"], r["sid"]); m = M.get(k); s = S.get(k)
    if not m or not s: continue
    rows.append(dict(model=r["model"], sid=r["sid"], v={"wrong": 0, "close": 1, "correct": 2}[r["verdict"]], rob=int("robotic" in r.get("faults", [])), bg=int("background noise" in r.get("faults", [])),
                     utmos=m["utmos"], dn_ovr=m["dn_ovr"], dn_sig=m["dn_sig"], dn_bak=m["dn_bak"], uv_per=m.get("uv_per", np.nan), h4=m["h4"], hnr=m["hnr"], floor_db=m["floor_db"], hiss=m["hiss_db"], dur=m["dur"], p_listener=s["v4_p_intended"], p_ver=s["ver_p_correct"]))
meas = ["utmos", "dn_ovr", "dn_sig", "dn_bak", "uv_per", "h4", "hnr", "floor_db", "hiss", "dur", "p_listener", "p_ver"]
def rho(sel, x, y):
    a = np.array([r[x] for r in sel], float); b = np.array([r[y] for r in sel], float); ok = np.isfinite(a)
    if ok.sum() < 8 or b[ok].std() == 0: return float("nan")
    return spearmanr(a[ok], b[ok])[0]
print("| measure | verdict (all 188) | robotic tick (all) | verdict (tiny only) | verdict (Piper only) | robotic (tiny) | robotic (Piper) | noise tick (all) |\n|---|---|---|---|---|---|---|---|")
T = [r for r in rows if "tiny" in r["model"]]; P = [r for r in rows if "piper" in r["model"]]
for m in meas:
    print(f"| {m} | {rho(rows,m,'v'):+.2f} | {rho(rows,m,'rob'):+.2f} | {rho(T,m,'v'):+.2f} | {rho(P,m,'v'):+.2f} | {rho(T,m,'rob'):+.2f} | {rho(P,m,'rob'):+.2f} | {rho(rows,m,'bg'):+.2f} |")
print("n rows", len(rows))
# machine vs ear on correct: listener top-1 agreement
for mo in ("old_piper", "new_piper", "old_tiny", "new_tiny"):
    sel = [r for r in rows if r["model"] == mo]; print(mo, "ear correct", sum(r["v"] == 2 for r in sel), "close", sum(r["v"] == 1 for r in sel), "wrong", sum(r["v"] == 0 for r in sel), "robotic", sum(r["rob"] for r in sel),
          "| listener top1", round(np.mean([S[("r4_" + mo, r["sid"])]["v4_top3"][0][0] == r["sid"] for r in sel]), 2), "| utmos", round(np.mean([r["utmos"] for r in sel]), 2), "| dn_ovr", round(np.mean([r["dn_ovr"] for r in sel]), 2))
json.dump(rows, open(f"{H}/ear_vs_machine_r4.json", "w"))
