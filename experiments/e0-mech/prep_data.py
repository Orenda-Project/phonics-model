"""Build the throwaway E0-mech dataset on spark. Stand-in audio = untuned probe wavs (synthetic, mechanics test only).
Run: ~/kamal/phonics-model/.venv-a/bin/python prep_data.py"""
import json, os, librosa, soundfile as sf
R=os.path.expanduser("~/kamal/phonics-model"); D=f"{R}/e0-mech"
os.makedirs(f"{D}/data/wavs",exist_ok=True)
cfg=json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json"))
sr=cfg["audio"]["sample_rate"]
json.dump({k:v[0] for k,v in cfg["phoneme_id_map"].items()},open(f"{D}/data/phonemes.json","w"),ensure_ascii=False,indent=1)
res=json.load(open(f"{R}/probe/piper-untuned/results.json"))
rows=res["rows"] if isinstance(res,dict) and "rows" in res else res
rows=[x for x in (rows if isinstance(rows,list) else rows.values()) if x.get("ls")==1.5 and x.get("ids")]
out=[]
for x in rows:
    y,s=sf.read(f"{R}/probe/piper-untuned/{x['sid']}_ls1.5.wav",dtype="float32")
    if y.ndim>1: y=y.mean(1)
    if s!=sr: y=librosa.resample(y,orig_sr=s,target_sr=sr)
    sf.write(f"{D}/data/wavs/{x['sid']}.wav",y,sr,subtype="PCM_16")
    out.append(f"{x['sid']}.wav|{x['sid']}|{' '.join(map(str,x['ids']))}")
open(f"{D}/data/metadata.csv","w").write("\n".join(out)+"\n")
print(len(out),"rows; sr",sr); print(out[:3])
