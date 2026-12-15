import json,collections,statistics as st,soundfile as sf,os
R=os.path.expanduser("~/kamal/phonics-model/round2")
ids=json.load(open(R+"/speaker_piper/scripts/ids2.json"))
inv={" ".join(map(str,[v[0],v[1],250,0]+v[2:])):k for k,v in ids.items()}
M=R+"/speaker_r10/data/mix"
seen={};
for l in open(M+"/metadata_iso.csv"):
    f,s,p=l.strip().split("|"); seen[f]=(s,p)
c=collections.defaultdict(list);miss=0
for f,(s,p) in seen.items():
    k=inv.get(p); 
    if k is None: miss+=1; continue
    c[k].append(f)
print("unique",len(seen),"unmapped",miss)
print("speakers",len({s for s,_ in seen.values()}))
print("missing",[k for k in ids if k not in c])
print(sorted((len(v),k) for k,v in c.items()))
d=[];srs=set();ch=set();sub=set()
for f in seen:
    i=sf.info(M+"/wavs/"+f); d.append(i.duration); srs.add(i.samplerate);ch.add(i.channels);sub.add(i.subtype)
print(srs,ch,sub,"dur min/med/max/total",min(d),st.median(d),max(d),sum(d))
print(sorted({s for s,_ in seen.values()}))
