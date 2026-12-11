import json, csv, numpy as np, collections, sys
d=json.load(open("_tmp/diag1.json")); S=d["summ"]; A=json.load(open("_tmp/audit1.json"))
inv={r["sid"]:r for r in csv.DictReader(open("../../inventory/en.tsv"),delimiter="\t")}
# audit
print("TRAIN CLIP AUDIT (converted vs source)")
byc=collections.defaultdict(list)
for r in A: byc[inv[r["sid"]]["class"]].append(r)
def nm(L,k): 
    v=[x[k] for x in L if x.get(k) is not None and x[k]==x[k]]; return np.mean(v) if v else float('nan')
for c,L in byc.items():
    print(f"{c:16s} n={len(L):3d} hnr conv={nm(L,'hnr_db'):5.1f} src={nm(L,'src_hnr_db'):5.1f}  voiced conv={nm(L,'voiced_frac'):.2f} src={nm(L,'src_voiced_frac'):.2f} dur conv={nm(L,'dur'):.2f} src={nm(L,'src_dur'):.2f} clipfrac max?")
# per-speaker/origin
byo=collections.defaultdict(list)
for r in A: byo[r["origin"]].append(r)
for o,L in byo.items(): print(o,len(L),"hnr conv",round(nm(L,'hnr_db'),1),"src",round(nm(L,'src_hnr_db'),1))
bad=[r for r in A if inv[r["sid"]]["class"] in("vowel","continuant","voiced_fricative") and r["hnr_db"]<r["src_hnr_db"]-6]
print("voiced clips with HNR >6 dB worse than source:",len(bad),"of",sum(1 for r in A if inv[r["sid"]]["class"] in("vowel","continuant","voiced_fricative")))
print("clips with lead>0.15 s",sum(1 for r in A if r["lead_s"]>0.15),"onset_click>0.5",sum(1 for r in A if r["onset_click"]>0.5))
# per sound table
sids=list(inv)
print("\nPER SOUND (r1 default ls1 'D', r1 noise0.3 'L'  vs train_converted 'T', real_val 'V'):")
print("sound            n_tr dur(T/V/D/L)         voiced(T/V/D/L)      hnr(T/D/L)       cog(T/D/L)         F1/F2 T vs D            faults")
faults={}
for s in sids:
    T=S["train_converted"][s]; V=S["real_val"][s]; D=S["r1_default_ls1"][s]; L=S["r1_low_ls1"][s]
    n=sum(1 for r in A if r["sid"]==s)
    f=[]; c=inv[s]["class"]
    # identity
    if c in("continuant","voiced_fricative","stop","stop_like","combo","h","vowel"):
        if abs(D["voiced_frac"]-T["voiced_frac"])>0.35 and abs(D["voiced_frac"]-V["voiced_frac"])>0.35: f.append("ID:voicing")
        if c not in("vowel",) and (D["cog_hz"]/T["cog_hz"]>1.6 or D["cog_hz"]/T["cog_hz"]<0.6): f.append("ID:cog")
        if c=="vowel" and T.get("F1") and D.get("F1") and (abs(D["F1"]-T["F1"])/T["F1"]>0.25 or abs(D["F2"]-T["F2"])/T["F2"]>0.2): f.append("ID:formants")
        if D["dur"]<0.5*T["dur"] or D["dur"]>1.6*T["dur"]: f.append("ID/len")
    # noise
    if D["hnr_db"]<T["hnr_db"]-3 and c in("vowel","continuant","voiced_fricative","stop_like"): f.append("NOISE:hnr")
    if T["hnr_db"]<V["hnr_db"]-4 and c in("vowel","continuant","voiced_fricative","stop_like"): f.append("NOISE:target")
    if d["seedvar"][f"r1_default_ls1|{s}"]["mcd_between_seeds"]>1.2*np.median([v["mcd_between_seeds"] for k,v in d["seedvar"].items() if k.startswith("r1_default_ls1|")]) : f.append("NOISE:seed-var")
    # mismatch to real
    if abs(D["dur"]-V["dur"])>0.5*max(V["dur"],0.2) and abs(D["dur"]-V["dur"])>0.15: f.append("REAL:dur")
    if n<6: f.append(f"thin({n})")
    faults[s]=f
    print(f"{s:17s}{n:3d} {T['dur']:.2f}/{V['dur']:.2f}/{D['dur']:.2f}/{L['dur']:.2f}  {T['voiced_frac']:.2f}/{V['voiced_frac']:.2f}/{D['voiced_frac']:.2f}/{L['voiced_frac']:.2f}  {T['hnr_db']:5.1f}/{D['hnr_db']:5.1f}/{L['hnr_db']:5.1f}  {T['cog_hz']:5.0f}/{D['cog_hz']:5.0f}/{L['cog_hz']:5.0f}  {T.get('F1',0):4.0f},{T.get('F2',0):4.0f} vs {D.get('F1',0):4.0f},{D.get('F2',0):4.0f}  {' '.join(f)}")
json.dump(faults,open("_tmp/faults1.json","w"))
cnt=collections.Counter(x.split(":")[0].split("/")[0].split("(")[0] for f in faults.values() for x in f); print(cnt)
