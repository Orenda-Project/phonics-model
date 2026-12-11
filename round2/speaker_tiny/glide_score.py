import json,sys,numpy as np
GL=["oi-oy","ow-ou","long-a","long-i","long-o","r-ear","r-air","r-ure","aw-au","r-or","long-e"]
def d2(r):
    f=r["m"].get("formants")
    if not f or any(v is None for v in (f[0][1],f[2][1])): return None
    return f[2][1]-f[0][1]
for tag in sys.argv[1:]:
    R=json.load(open(f"out/{tag}/results.json"))["rows"]
    real={r["sid"]:d2(r) for r in R if r["set"]=="real_val" and r["sid"] in GL and d2(r) is not None}
    ok=tot=0; per={}
    for r in R:
        if r["set"].startswith("val_") and r["sid"] in real and r["voice"] in ("alice","v01","v03","v08") and d2(r) is not None:
            tot+=1; g=abs(d2(r)-real[r["sid"]])<600; ok+=g; per.setdefault(r["sid"],[]).append(g)
    print(tag,"formant-F2-movement agreement (within 600 Hz of the real clip's):",f"{ok}/{tot}",{k:f"{sum(v)}/{len(v)}" for k,v in per.items()})
