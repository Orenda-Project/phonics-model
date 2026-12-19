import json, os, copy
p="stages10.json"; st=json.load(open(p))
base=next(s for s in st if s["name"]=="td5a")
names={s["name"] for s in st}
new=[]
for n,lr,seed,avc,init in [("td5d","2.5e-4",453,"0.15","se1"),("td5e","2e-4",454,"0.25","se1"),("td5f","2e-4",455,"0.15","X1")]:
    if n in names: continue
    s=copy.deepcopy(base); s.update(name=n, lr=lr, seed=seed, init=init); s["env"]=dict(s["env"], AVCMIX=avc); new.append(s)
def done(s): return os.path.exists("runs/" + s["name"] + "/step.txt")
first=next((i for i,s in enumerate(st) if s.get("gen")=="A" and not done(s)), len(st))
st[first:first]=new
open(p+".tmp","w").write(json.dumps(st,indent=1)); os.replace(p+".tmp",p)
print("queued",[s["name"] for s in new],"at",first, "next pending:", [s["name"] for s in st[first:first+5]])
