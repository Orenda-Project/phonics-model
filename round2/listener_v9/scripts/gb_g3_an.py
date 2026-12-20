import csv,collections,sys,numpy as np
L={}
for f in ("G3_LABELS.tsv","G3NNP_LABELS.tsv"):
    for r in csv.DictReader(open("g3/"+f),delimiter="\t"): L[r["gid"]]=r
OK=("CLEAN","VHEARD","NOTARGET_NOVOWEL")
S=[r for r in csv.DictReader(open("g3/GB_SCORES.tsv"),delimiter="\t")]
for m in sorted(set(r["model"] for r in S)):
    own=[r for r in S if r["model"]==m and r["kind"]=="own" and r["gid"] in L and ((L[r["gid"]]["part"]=="T2H" and L[r["gid"]]["ph_label"] in OK) or (L[r["gid"]]["part"]=="NNP" and L[r["gid"]]["ph_label"] in ("CLEAN","VHEARD")))]
    near=[r for r in S if r["model"]==m and r["kind"]=="near"]
    cons=[r for r in own if L[r["gid"]]["sound"].startswith(("stop","cons","digraph","extra"))]
    f=lambda x: "%.1f (n=%d)"%(100*np.mean([int(r["acc_ship"]) for r in x]),len(x)) if x else "-"
    print(m,"CLEAN accept",f(own),"| consonants",f(cons),"| child phone near-wrong accept",f(near))
