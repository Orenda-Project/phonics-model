"""Synthesize 5 single phonemes (ids ^ _ p _ $) with the E0-mech ONNX and the untuned ONNX. Run in .venv-a."""
import json, os, numpy as np, onnxruntime as ort, soundfile as sf
R=os.path.expanduser("~/kamal/phonics-model"); D=f"{R}/e0-mech"; os.makedirs(f"{D}/synth",exist_ok=True)
SND={"s":("cons-s",31),"m":("cons-m",25),"p":("stop-p",28),"short_a":("short-a",39),"sh":("digraph-sh",96)}
V={"tuned":f"{D}/export/en_GB-e0mech-medium.onnx","untuned":f"{R}/voices/en/en_GB/alba/medium/en_GB-alba-medium.onnx"}
out={}
for tag,path in V.items():
    s=ort.InferenceSession(path,providers=["CPUExecutionProvider"])
    if tag=="tuned": print("inputs",[(i.name,i.type,i.shape) for i in s.get_inputs()])
    for name,(sid,i) in SND.items():
        for ls in (1.0,1.5):
            ids=np.array([[1,0,i,0,2]],dtype=np.int64)
            np.random.seed(0)
            y=s.run(None,{"input":ids,"input_lengths":np.array([5],dtype=np.int64),"scales":np.array([0.667,ls,0.8],dtype=np.float32)})[0].squeeze()
            sf.write(f"{D}/synth/{tag}_{name}_ls{ls}.wav",y,22050)
            out[f"{tag}_{name}_ls{ls}"]=(round(len(y)/22050,3),round(float(np.abs(y).max()),4))
for k,v in out.items(): print(k,"dur",v[0],"peak",v[1])
json.dump(out,open(f"{D}/synth/results.json","w"),indent=1)
