"""Ladder table: measures (agg_r5 columns) + frozen-listener top-1 / mean p on the copy rows + params. usage: ladder_table.py GRP row1 row2 ... (row names like cp_real cp_r4 cp_a1x)"""
import sys, json, numpy as np, os
H = "res"; grp = sys.argv[1]; rows = sys.argv[2:]
sel = {"all88": lambda r: r["grp"] in ("human", "rc"), "web": lambda r: r["grp"] == "web", "t1": lambda r: r["t1"], "all": lambda r: True}[grp]
P = json.load(open(f"{H}/params.json")) if os.path.exists(f"{H}/params.json") else {}
cols = ["utmos", "dn_ovr", "mel_l1", "mrstft", "f0_cents", "vuv_err", "uv_per", "h4", "hnr", "floor_db"]
print("| row | params (M) | fp16 MB | " + " | ".join(cols) + " | listener top-1 | listener mean p |\n|" + "---|" * (len(cols) + 5))
for r in rows:
    ms = [json.loads(l) for l in open(f"{H}/m_{r}.jsonl")]; ms = [m for m in ms if sel(m)]
    idm = {m["id"] for m in ms}
    sc = f"{H}/s_{r}.jsonl"; lis = ""
    if os.path.exists(sc):
        cl = {json.loads(l)["path"]: json.loads(l) for l in open(f"{H}/clips_{r}.jsonl")}
        S = [json.loads(l) for l in open(sc)]; S = [s for s in S if cl.get(s["id"].split("/", 1)[1] if False else s.get("path", ""), {}).get("id", None) in idm] if False else S
        key = {}
        for l in open(f"{H}/clips_{r}.jsonl"):
            c = json.loads(l); key[os.path.basename(c["path"])] = c["id"]
        S = [s for s in S if key.get(os.path.basename(s["id"]), None) in idm]
        if S: lis = f"{np.mean([s['v4_top3'][0][0] == s['sid'] for s in S]):.2f} | {np.mean([s['v4_p_intended'] for s in S]):.2f}"
    if not lis and r == "cp_real":
        lis = "(see note) | "
    pr = P.get(r, ["", ""])
    f = lambda k, d=2: f"{np.nanmean([m.get(k, np.nan) for m in ms]):.{d}f}"
    print(f"| {r} | {pr[0]} | {pr[1]} | " + " | ".join(f(k, 3 if k in ('mel_l1', 'vuv_err', 'uv_per') else 2) for k in cols) + f" | {lis or ' | '} |")
