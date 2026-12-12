"""Laptop evaluation of a round 7 student vocoder (CPU, no spark). MACHINE numbers only; listener = tiny v5 (3 MB ONNX, round2/listener_v4/export/v5, verifier threshold 0.10), NOT the big v6.
 python3 eval_local.py CK.pt TAG [--half] [--q8]
1. copy-synthesis: real reference clips (human teacher + ReadingCraft, local round2/speaker_r4/listen_raw; TEST ONLY, never uploaded) -> our mel + F0 -> student
2. behind the acoustic model: the r5 tiny export (final5 ONNX, public-safe acoustic model, voice alice / method seedvc) is cut at the vocoder input (mel + pitch), the student replaces its vocoder, same gate + natural lengths
Outputs: SCR/ev_<TAG>/{cs,ac}/<sid>.wav, res/local_<TAG>.json (table rows).  Baselines: t5 = the unchanged final5 ONNX (round 5 tiny)."""
import os, sys, json, math, numpy as np, soundfile as sf, librosa, torch, torch.nn.functional as F
R = "/home/oye/Documents/free_work/phonics-model/round2"; SCR = "/tmp/claude-1000/s/305642130852/scratchpad/r7"; H7 = f"{R}/speaker_r7"
sys.path.append(f"{SCR}/lib"); sys.path.insert(0, f"{H7}/scripts"); sys.path.insert(0, f"{R}/speaker_tiny")
import onnx, onnxruntime as ort
from voc7 import GenS
SRC = 22050; HOP = 256; NMEL = 80
FB = torch.tensor(librosa.filters.mel(sr=SRC, n_fft=1024, n_mels=NMEL, fmin=0, fmax=11025), dtype=torch.float32); WIN = torch.hann_window(1024)
def mel_of(y):
    S = torch.stft(y, 1024, HOP, 1024, WIN, center=True, pad_mode="reflect", return_complex=True); return torch.log(torch.clamp(FB @ (S.real ** 2 + S.imag ** 2 + 1e-9).sqrt(), min=1e-5))
def f0_of(y, nf):
    import parselmouth
    out = np.zeros((2, nf), np.float32)
    try:
        p = parselmouth.Sound(np.asarray(y, np.float64), SRC).to_pitch_ac(time_step=HOP / SRC, pitch_floor=60, pitch_ceiling=600); f = np.array([p.get_value_at_time(i * HOP / SRC) for i in range(nf)]); v = np.isfinite(f) & (f > 0)
        out[0, v] = (np.log(f[v]) - math.log(150.0)) / 0.5; out[1, v] = 1
    except Exception: pass
    return out
ck_path, tag = sys.argv[1], sys.argv[2]; half = "--half" in sys.argv; q8 = "--q8" in sys.argv
c = torch.load(ck_path, map_location="cpu", weights_only=False); G = GenS(c["c"]); G.load_state_dict(c["G"]); G.eval()
with torch.no_grad():
    for p in G.parameters():
        if q8 and p.dim() > 1: s = p.abs().amax(tuple(range(1, p.dim())), keepdim=True).clamp_min(1e-8) / 127; p.copy_((p / s).round().clamp(-127, 127) * s)
        elif half or q8: p.copy_(p.half().float())
OUT = f"{SCR}/ev_{tag}"; [os.makedirs(f"{OUT}/{d}", exist_ok=True) for d in ("cs", "ac", "t5")]
# ---- listener v5 tiny (3 MB)
LV = f"{R}/listener_v4/export/v5"; sys.path.insert(0, LV); from listener_v4_features import prepare
sids = json.load(open(f"{LV}/sids.json")); thr = json.load(open(f"{LV}/thresholds.json"))["3mb"]["verifier_p_correct_accept_above"]["0.10"]; ls = ort.InferenceSession(f"{LV}/listener_v5_tiny_3mb.onnx", providers=["CPUExecutionProvider"])
def listen(y, sid):
    y16 = librosa.resample(y.astype(np.float32), orig_sr=SRC, target_sr=16000); y16 = y16 / (np.abs(y16).max() + 1e-9) * 0.9; _, ix = librosa.effects.trim(y16, top_db=40); mg = int(0.05 * 16000); y16 = y16[max(0, ix[0] - mg):ix[1] + mg]
    lp, pc = ls.run(None, {"logmel": prepare(y16)[None, None], "sid": np.array([sids.index(sid)], dtype=np.int64)}); p = np.exp(lp[0])[:47]; return int(np.argmax(p)) == sids.index(sid), float(pc[0]) > thr, float(p[sids.index(sid)])
def melL1(a, b):
    A, B = mel_of(torch.tensor(a)), mel_of(torch.tensor(b)); n = min(A.shape[1], B.shape[1]); A, B = A[:, :n], B[:, :n]; lev = torch.log(B.exp().sum(0) + 1e-9); act = lev > lev.max() - 3.45; return float((A[:, act] - B[:, act]).abs().mean())
res = {"tag": tag, "ck": os.path.basename(ck_path), "step": c.get("step"), "c": c["c"], "params": sum(p.numel() for p in G.parameters()), "half": half, "q8": q8, "listener": "tiny v5 3MB (not v6)"}
# ---- 1. copy synthesis of real clips (and the real clips themselves for the ceiling)
rows = {"real": [], "cs": []}
for src in ("human", "readingcraft"):
    for f in sorted(os.listdir(f"{R}/speaker_r4/listen_raw/{src}")):
        sid = f[:-4]; y, sr = sf.read(f"{R}/speaker_r4/listen_raw/{src}/{f}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; y = librosa.resample(y, orig_sr=sr, target_sr=SRC) if sr != SRC else y
        L = len(y); yp = np.pad(y, (0, (-L) % HOP))
        with torch.no_grad(): m = mel_of(torch.tensor(yp))[None]; w = G(m, torch.tensor(f0_of(yp, m.shape[2]))[None])[0, :L].numpy()
        sf.write(f"{OUT}/cs/{src}_{sid}.wav", w, SRC)
        a = listen(y, sid); b = listen(w, sid); rows["real"].append((src, sid) + a); rows["cs"].append((src, sid) + b + (melL1(w, y),))
# ---- 2. behind the acoustic model (r5 tiny ONNX cut at the vocoder input)
M5 = f"{R}/speaker_tiny/export/final5"; meta = json.load(open(f"{M5}/tiny_speaker_meta.json")); nat = json.load(open(f"{M5}/natural_lengths.json"))
mm = onnx.load(f"{M5}/tiny_speaker_fp16.onnx"); mm.graph.output.extend([onnx.helper.make_tensor_value_info("/voc/Concat_output_0", onnx.TensorProto.FLOAT, None)]); onnx.save(mm, f"{SCR}/final5_cut.onnx")
sess = ort.InferenceSession(f"{SCR}/final5_cut.onnx", providers=["CPUExecutionProvider"]); acr, t5r = [], []
for sid in meta["sounds"]:
    fr = 1 + round(nat[sid] * SRC / HOP)
    wave, v82 = sess.run(None, {"sound_ids": np.array([[meta["sounds"].index(sid)]], np.int64), "frames": np.array([[fr]], np.int64), "voice": np.array([meta["voices"].index("alice")], np.int64), "method": np.array([meta["methods"].index("seedvc")], np.int64)})
    mel = torch.tensor(v82[:, :80]); f0 = torch.tensor(v82[:, 80:82])
    with torch.no_grad():
        y = G(mel, f0)[0]; g = torch.sigmoid((mel.max(1).values - (-8.5)) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
        y = y[:(fr - 1) * HOP]; y = y * F.interpolate(g[None], size=y.shape[-1], mode="linear", align_corners=True)[0, 0]; y = y.numpy()
    sf.write(f"{OUT}/ac/{sid}.wav", y, SRC); sf.write(f"{OUT}/t5/{sid}.wav", wave[0], SRC); acr.append((sid,) + listen(y, sid)); t5r.append((sid,) + listen(wave[0], sid))
def summ(r, o=2): return {"n": len(r), "top1": float(np.mean([x[o] for x in r])), "ok": float(np.mean([x[o + 1] for x in r]))}
res["real_human"] = summ([r for r in rows["real"] if r[0] == "human"]); res["real_rc"] = summ([r for r in rows["real"] if r[0] != "human"])
res["cs_human"] = summ([r for r in rows["cs"] if r[0] == "human"]); res["cs_rc"] = summ([r for r in rows["cs"] if r[0] != "human"]); res["cs_melL1"] = float(np.mean([r[-1] for r in rows["cs"]]))
res["ac_r7"] = summ(acr, 1); res["t5_r5tiny"] = summ(t5r, 1)
json.dump(res, open(f"{H7}/res/local_{tag}.json", "w"), indent=1); print(json.dumps(res, indent=1))
