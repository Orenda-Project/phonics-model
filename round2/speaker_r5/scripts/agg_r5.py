"""Aggregate measure files -> markdown table. usage: agg_r5.py [--grp all88|web|t1|all] res/m_*.jsonl   (rows in the order given)"""
import sys, json, collections, numpy as np
args = sys.argv[1:]; grp = "all88"
if args[0] == "--grp": grp = args[1]; args = args[2:]
cols = [("n", None), ("utmos", "utmos"), ("dn_ovr", "dn_ovr"), ("mel_l1", "mel_l1"), ("mrstft", "mrstft"), ("f0_cents", "f0_cents"), ("vuv_err", "vuv_err"), ("uv_per", "uv_per"), ("h4", "h4"), ("hnr", "hnr"), ("floor_db", "floor_db"), ("edge_db", "edge_db"), ("hiss_db", "hiss_db")]
sel = {"all88": lambda r: r["grp"] in ("human", "rc"), "web": lambda r: r["grp"] == "web", "t1": lambda r: r["t1"], "all": lambda r: True}[grp]
print("| row | " + " | ".join(c[0] for c in cols) + " |"); print("|" + "---|" * (len(cols) + 1))
for f in args:
    rs = [json.loads(l) for l in open(f)]; rs = [r for r in rs if sel(r)]
    if not rs: continue
    print(f"| {rs[0]['row']} | {len(rs)} | " + " | ".join(f"{np.nanmean([r.get(k, np.nan) for r in rs]):.2f}" if k not in ("mel_l1", "vuv_err", "uv_per") else f"{np.nanmean([r.get(k, np.nan) for r in rs]):.3f}" for _, k in cols[1:]) + " |")
