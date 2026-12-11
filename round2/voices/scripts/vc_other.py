"""kNN-VC / OpenVoice v2 / CosyVoice3 VC with the owner's vc-zoo settings (copied from vc-zoo/r_knn.py, r_ov.py, r_cosy.py; nothing there changed).
  python vc_other.py METHOD VOICES SRCLIST      METHOD = knnvc | openvoice | cosyvoice_vc     (abs path for SRCLIST or 'all')
knnvc: prematched=True, topk 4, matching set = refs/long/<voice>.wav (the owner used ~30 s long refs; Alice only her 11 s clip).
openvoice: tone-colour converter, tau default 0.3, watermark off, target embedding from the long ref. cosyvoice_vc: inference_vc(source, ref 10-15 s), seed 1."""
import sys, os, json, glob, traceback, time, numpy as np, soundfile as sf, torch
V = os.path.expanduser("~/kamal/phonics-model/round2/voices"); Z = os.path.expanduser("~/kamal/vc-zoo")
method, voices, srcl = sys.argv[1:4]
vs = [x["voice"] for x in json.load(open(V + "/refs/voices.json"))] if voices == "all" else voices.split(",")
names = [json.loads(l)["name"] for l in open(V + "/work/sources.jsonl")] if srcl == "all" else [l.strip() for l in open(srcl) if l.strip()]
def load_(p, *a, **k):
    y, sr = sf.read(str(p), dtype="float32", always_2d=True); return torch.from_numpy(y.T.copy()), sr
import torchaudio; torchaudio.load = load_
def jobs():
    for v in vs:
        os.makedirs(f"{V}/raw/{method}/{v}", exist_ok=True)
        for nm in names:
            o = f"{V}/raw/{method}/{v}/{nm}.wav"
            if not os.path.exists(o): yield nm, v, o
t0 = time.time(); n = 0
if method == "knnvc":
    os.environ["TORCH_HOME"] = Z + "/torch"
    k = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device="cuda"); cache = {}
    for nm, v, o in jobs():
        try:
            if v not in cache: cache[v] = k.get_matching_set([f"{V}/refs/long30/{v}.wav"])
            w = k.match(k.get_features(f"{V}/work/src44/{nm}.wav"), cache[v], topk=4); sf.write(o, w.cpu().numpy(), 16000); n += 1
        except Exception: print("FAIL", nm, v, traceback.format_exc()[-300:], flush=True)
elif method == "openvoice":
    sys.path.insert(0, Z + "/repos/OpenVoice"); sys.path.append(Z + "/zenv/lib/python3.12/site-packages"); from openvoice.api import ToneColorConverter
    ck = glob.glob(Z + "/hf/hub/models--myshell-ai--OpenVoiceV2/snapshots/*/converter")[0]
    tc = ToneColorConverter(ck + "/config.json", device="cuda", enable_watermark=False); tc.load_ckpt(ck + "/checkpoint.pth"); se = {}
    def getse(p):
        if p not in se: se[p] = tc.extract_se([p])
        return se[p]
    for nm, v, o in jobs():
        try:
            s = f"{V}/work/src44/{nm}.wav"
            tc.convert(audio_src_path=s, src_se=getse(s), tgt_se=getse(f"{V}/refs/long30/{v}.wav"), output_path=o, message=""); n += 1
        except Exception: print("FAIL", nm, v, traceback.format_exc()[-300:], flush=True)
else:
    R = "/home/taleemabad/kamal/tts-zoo/repos/CosyVoice"; sys.path[:0] = [R, R + "/third_party/Matcha-TTS"]
    from cosyvoice.cli.cosyvoice import AutoModel
    cv = AutoModel(model_dir="/home/taleemabad/kamal/tts-zoo/hf_home/cosyvoice3")
    for nm, v, o in jobs():
        try:
            torch.manual_seed(1)
            a = torch.cat([j["tts_speech"] for j in cv.inference_vc(f"{V}/work/src44/{nm}.wav", f"{V}/refs/{v}.wav", stream=False)], -1).squeeze().cpu().numpy()
            sf.write(o, a, cv.sample_rate); n += 1
        except Exception: print("FAIL", nm, v, traceback.format_exc()[-300:], flush=True)
    
print("DONE", method, n, round(time.time() - t0), flush=True)
