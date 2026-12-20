import csv,numpy as np
L={}
for f in ("G3_LABELS.tsv","G3NNP_LABELS.tsv"):
    for r in csv.DictReader(open("g3/"+f),delimiter="\t"): L[r["gid"]]=r
OK=("CLEAN","VHEARD","NOTARGET_NOVOWEL")
S=list(csv.DictReader(open("g3/GB_SCORES.tsv"),delimiter="\t"))
def sel(m,kind):
    out=[]
    for r in S:
        if r["model"]!=m or r["kind"]!=kind: continue
        if kind=="own":
            l=L.get(r["gid"]); 
            if not l or not ((l["part"]=="T2H" and l["ph_label"] in OK) or (l["part"]=="NNP" and l["ph_label"] in ("CLEAN","VHEARD"))): continue
        out.append((float(r["pc"]),float(r["thr_ship"])))
    return np.array(out)
models=sorted(set(r["model"] for r in S)); 
for tgt in (8.3,10.8,15.4):
    line=[]
    for m in models:
        o=sel(m,"own"); n=sel(m,"near")
        best=None
        for a in np.linspace(0.5,1.6,221):
            nw=100*np.mean(n[:,0]>=n[:,1]*a); cl=100*np.mean(o[:,0]>=o[:,1]*a)
            if best is None or abs(nw-tgt)<abs(best[0]-tgt): best=(nw,cl)
        line.append(f"{m} CLEAN {best[1]:.1f}@nw{best[0]:.1f}")
    print("matched near-wrong ~",tgt,"|"," | ".join(line))
print("--- threshold scale a (thr*a) giving CLEAN ~59.0 (td5b ship level)")
for m in models:
    o=sel(m,"own"); n=sel(m,"near"); best=None
    for a in np.linspace(0.5,1.6,221):
        nw=100*np.mean(n[:,0]>=n[:,1]*a); cl=100*np.mean(o[:,0]>=o[:,1]*a)
        if best is None or abs(cl-59.0)<abs(best[1]-59.0): best=(nw,cl,a)
    print(m,"CLEAN %.1f near-wrong %.1f at scale %.3f"%(best[1],best[0],best[2]))
