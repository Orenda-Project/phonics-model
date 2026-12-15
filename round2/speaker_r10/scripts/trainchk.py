import json,os,collections
R=os.path.expanduser("~/kamal/phonics-model"); D=f"{R}/round2/speaker_r10/data/mix"
ids=json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); inv={" ".join(map(str,[v[0],v[1],250,0]+v[2:])):k for k,v in ids.items()}
T={"cons-v","cons-z","digraph-th-voiced","digraph-zh"}
seen={}; cnt=collections.Counter()
for l in open(f"{D}/metadata_K.csv"):
    f,s,p=l.rstrip("\n").split("|")[:3]; k=inv.get(p)
    if k in T:
        cnt[k]+=1
        if f not in seen: seen[f]=(k,s)
print("rows per sound",dict(cnt),"unique wavs",collections.Counter(k for k,_ in seen.values()))
os.makedirs("res/crit/trainchk",exist_ok=True)
with open("res/crit/trainchk/clips.jsonl","w") as o:
    for i,(f,(k,s)) in enumerate(seen.items()):
        pth=os.path.realpath(f"{D}/wavs/{f}")
        if os.path.exists(pth): o.write(json.dumps({"row":f"{k}#{i}","sid":k,"path":pth,"ls":1.0,"dur":0.0})+"\n")
