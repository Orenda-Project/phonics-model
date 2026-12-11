"""process.py : raw audio -> clips, gates, ASR flags, manifest rows.
usage: process.py SRCKEY   (SRCKEY defined in SOURCES below)
Writes clips/<spk>/<sid>_<n>.wav, appends to manifest.jsonl (kept) and rejects.jsonl (rejected, with reason)."""
import sys,os,re,json,subprocess,csv,tempfile
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"eval"))
import numpy as np, soundfile as sf, librosa
import gates
FF=os.path.expanduser("~/kamal/bin/ffmpeg")
SR=22050
UNAMBIG_NAMES=set('bee dee gee jay kay ell em en eff ess tee pee cue vee zed zee ex aitch'.split())
IPA={r["sid"]:(r["ipa_uk"],r["class"]) for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"inventory","en.tsv")),delimiter="\t")}

def conv(src,dst):
    subprocess.run([FF,"-v","error","-y","-i",src,"-ac","1","-ar",str(SR),"-sample_fmt","s16",dst],check=True)

def segments(y,db=-38,gap=0.15,minlen=0.04):
    hop=int(0.01*SR); n=len(y)//hop
    e=20*np.log10(np.sqrt((y[:n*hop].reshape(n,hop)**2).mean(1))+1e-9)
    act=e>e.max()+db
    segs=[];i=0
    while i<n:
        if act[i]:
            j=i
            while j<n and act[j]: j+=1
            segs.append([i,j]); i=j
        else: i+=1
    merged=[]
    for s in segs:
        if merged and (s[0]-merged[-1][1])*0.01<gap: merged[-1][1]=s[1]
        else: merged.append(s)
    return [(a*0.01,b*0.01) for a,b in merged if (b-a)*0.01>=minlen]

def write_clip(y,t0,t1,path,pad=0.03):
    a=max(0,int((t0-pad)*SR)); b=min(len(y),int((t1+pad)*SR))
    z=y[a:b].astype(np.float32)
    # peak-normalise to -6 dBFS so the level gates test shape, not file gain
    pk=np.abs(z).max()
    if pk>0: z=z*(0.5/pk)
    sf.write(path,z,SR,subtype="PCM_16")
    return len(z)/SR

def run(srckey,SOURCES):
    S=SOURCES[srckey]
    out=os.path.expanduser("~/kamal/phonics-model/webharvest")
    man=open(f"{out}/manifest.jsonl","a"); rej=open(f"{out}/rejects.jsonl","a")
    cnt={}
    tmp=tempfile.mkdtemp(dir=f"{out}/raw")
    def reject(d):
        d["round"]=S.get("round",1); rej.write(json.dumps(d,ensure_ascii=False)+"\n"); rej.flush()
    for fn in sorted(os.listdir(f"{out}/{S.get('rawroot','raw')}/{S['dir']}")):
        ms=S["map"](fn)
        if ms and not isinstance(ms,list): ms=[ms]
        if not ms:
            reject({"src":srckey,"file":fn,"reason":"no sound id mapping (sound not in our 47 ids, or ambiguous)"}); continue
        wav=f"{tmp}/{fn}.wav"
        try: conv(f"{out}/{S.get('rawroot','raw')}/{S['dir']}/{fn}",wav)
        except Exception as ex:
            reject({"src":srckey,"file":fn,"reason":"decode failed"}); continue
        y,_=sf.read(wav,dtype="float32")
        segs=segments(y)
        for sid,label,spk in ms:
            info={"src":srckey,"file":fn,"sid":sid,"nseg":len(segs),"segs":[(round(a,2),round(b,2)) for a,b in segs],"total_s":round(len(y)/SR,2)}
            if not segs: reject({**info,"reason":"silent"}); continue
            takes=[]; cut="whole"
            if S["has_word"]:
                if len(segs)>=2 and segs[0][1]-segs[0][0]<=1.3 and segs[1][0]-segs[0][1]>=0.15:
                    takes=[segs[0]]; cut="first segment before example word"
                else:
                    reject({**info,"reason":"sound+word not cleanly separable (segments=%d)"%len(segs)}); continue
            elif S.get('pick'):
                takes=S['pick'](fn,segs)
                if not takes: reject({**info,'reason':'pick rule found no clean takes (segments=%d)'%len(segs)}); continue
                cut='repeated sound takes, example word skipped by position'
            elif len(segs)==1:
                takes=[segs[0]]
            else:
                d=[b-a for a,b in segs]
                if S.get("multi")=="repeat" and len(segs)<=4 and max(d)/min(d)<=1.7:
                    takes=segs; cut="repeated takes in one file, each kept separately"
                else:
                    reject({**info,"reason":"several unlike segments in a clip meant to be one sound"}); continue
            for a,b in takes:
                cnt[(spk,sid)]=cnt.get((spk,sid),0)+1
                os.makedirs(f"{out}/{S.get('clipsroot','clips')}/{spk}",exist_ok=True)
                rel=f"{S.get('clipsroot','clips')}/{spk}/{sid}_{cnt[(spk,sid)]}.wav"
                dur=write_clip(y,a,b,f"{out}/{rel}")
                res=gates.run_gates(f"{out}/{rel}",sid,with_asr=True)
                gv={r["gate"]:{"passed":r["passed"],"value":r["value"]} for r in res}
                asr=gv.get("10 letter name",{}).get("value")
                flags=["gate:"+r["gate"] for r in res if r["passed"] is False and not r["gate"].startswith("10")]
                words=re.findall(r"[a-z]+",(asr or "").lower())
                exw=re.sub(r"[^a-z]","",re.split(r"[-_]",os.path.splitext(fn)[0])[-1].lower()) if S["has_word"] else ""
                hard=[]
                if exw and exw in words: hard.append("example word leaked: "+exw)
                if sid not in gates.NAME_IS_SOUND and any(w in UNAMBIG_NAMES for w in words): hard.append("letter name heard: "+str(asr))
                if gv.get("10 letter name",{}).get("passed") is False: flags.append("asr:word-or-name-heard(soft)")
                if not words: flags.append("asr:nothing-heard")
                row={"path":rel,"sid":sid,"ipa":IPA[sid][0],"spk":spk,"accent":S["accent"],"source":S["label"],"url":S["url"](fn),
                     "site_label":label,"licence":S["licence"],"duration_s":round(dur,3),"cut":cut,"asr_text":asr,"gates":gv,"flags":flags,"tier":"research","round":S.get("round",1),"open_licence":S.get("open",False),
                     "gate_impl":"gates.py v0 with autocorrelation shim for Praat (approximate voicing/HNR)"}
                if hard:
                    reject({**row,"reason":"; ".join(hard)})
                    os.rename(f"{out}/{rel}",f"{out}/{S.get('clipsroot','clips')}/{spk}/_rejected_{os.path.basename(rel)}")
                else:
                    man.write(json.dumps(row,ensure_ascii=False)+"\n"); man.flush()
    print(srckey,"done",sum(cnt.values()),"clips")
