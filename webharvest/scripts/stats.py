import json,csv,collections,os
W=os.path.expanduser("~/kamal/phonics-model/webharvest")
inv=[r["sid"] for r in csv.DictReader(open(f"{W}/scripts/inventory/en.tsv"),delimiter="\t")]
kp=[json.loads(l) for l in open(f"{W}/manifest.jsonl")]
rj=[json.loads(l) for l in open(f"{W}/rejects.jsonl")]
srcs=sorted({d["source"] for d in kp})
cov=collections.defaultdict(lambda:collections.defaultdict(int))
for d in kp: cov[d["sid"]][d["source"]]+=1
bysrc=collections.defaultdict(list)
for d in kp: bysrc[d["source"]].append(d)
OPEN={"Wikimedia Commons IPA clips":"CC BY-SA 3.0 (open, share-alike)"}
NC={"Newcastle University IPA Online (audio from vowel videos)":"CC BY-NC 2.0 UK (non-commercial)"}
st={"total_clips":len(kp),"rejected_rows":len(rj),"speakers":sorted({d["spk"] for d in kp}),
 "sounds_covered":sorted({d["sid"] for d in kp}),"sounds_missing":[s for s in inv if s not in {d["sid"] for d in kp}],
 "per_source":{s:{"clips":len(v),"sounds":len({d['sid'] for d in v}),"speakers":sorted({d['spk'] for d in v}),
    "clean_clips(no gate flags)":sum(1 for d in v if not d["flags"]),"flag_rate":round(sum(1 for d in v if d["flags"])/len(v),2)} for s,v in bysrc.items()},
 "open_cc_by_sa_clips":sum(1 for d in kp if d["source"] in OPEN),"cc_nc_clips":sum(1 for d in kp if d["source"] in NC),
 "reject_reasons":collections.Counter((r.get("src") or r.get("source","?"),r["reason"][:60]) for r in rj).most_common(40) and [[list(k),v] for k,v in collections.Counter((r.get("src") or r.get("source","?")[:12],r["reason"][:60]) for r in rj).most_common(40)],
 "thin_sounds(<=2 clips total)":[s for s in inv if sum(cov[s].values())<=2],
 "disk_mb":round(sum(os.path.getsize(os.path.join(dp,f)) for dp,_,fs in os.walk(W) for f in fs)/1e6,1)}
json.dump(st,open(f"{W}/stats.json","w"),indent=1,ensure_ascii=False)
rows=[["sid"]+srcs+["total"]]
for s in inv: rows.append([s]+[cov[s].get(x,0) for x in srcs]+[sum(cov[s].values())])
csv.writer(open(f"{W}/coverage.csv","w",newline="")).writerows(rows)
# sample: up to 2 clips per sound from the 3 best sources (most sounds, then lowest flag rate)
best=sorted(bysrc,key=lambda s:(-len({d['sid'] for d in bysrc[s]}),st["per_source"][s]["flag_rate"]))[:3]
sample=[]
for sid in inv:
    pick=[]
    for s in best:
        c=[d for d in bysrc[s] if d["sid"]==sid]
        c.sort(key=lambda d:(len(d["flags"]),d["path"]))
        if c: pick.append(c[0])
    sample+= pick[:2]
json.dump({"best_sources":best,"sample":[d["path"] for d in sample]},open(f"{W}/sample_list.json","w"))
print(json.dumps({k:v for k,v in st.items() if k not in("reject_reasons",)},indent=1,ensure_ascii=False)[:3500])
print(best)
