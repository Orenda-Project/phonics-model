"""Spark: run the jobs of ONE model family. Usage: python run_convert.py seed|openvoice|knnvc|praat|eqmatch
Outputs: out/<model>/<src_id>__<voice>.wav (existing files are skipped; nothing is ever deleted).
seed = Seed-VC plain + Seed-VC f0 (jobs with model seed / seedf0). Settings as round 5: 30 diffusion steps, auto F0 adjust, seed 1, 0.15 s pad each side."""
import sys, os, json, glob, time, traceback, numpy as np, soundfile as sf
V = os.path.expanduser('~/kamal/phonics-model/round2/vc_aug'); PV = os.path.expanduser('~/kamal/phonics-model/round2/voices'); Z = os.path.expanduser('~/kamal/vc-zoo')
fam = sys.argv[1]; fams = {'seed': ('seed', 'seedf0')}.get(fam, (fam,))
voices = {v['voice']: v for v in json.load(open(V + '/voices/voices.json'))}
jobs = [j for j in json.load(open(V + '/jobs.json')) if j['model'] in fams]
# weak sounds first (so the review set fills early)
from ids import WEAK_SPK
jobs.sort(key=lambda j: (0 if j['spk_id'] in WEAK_SPK else 1, j['src_id'], j['voice']))
def outp(j): return f"{V}/out/{j['model']}/{j['src_id']}__{j['voice']}.wav"
def refp(v, long=False): return f"{V}/voices/" + voices[v]['long' if long else 'ref']
def padded(j):
    os.makedirs(V + '/work/pad', exist_ok=True); y, sr = sf.read(f"{V}/src/{j['wav']}", dtype='float32'); p = np.zeros(int(0.15 * sr), dtype='float32')
    f = f"{V}/work/pad/{j['src_id']}.wav"; sf.write(f, np.concatenate([p, y, p]), sr); return f
for m in fams: os.makedirs(f'{V}/out/{m}', exist_ok=True)
t0 = time.time(); n = 0
if fam == 'seed':
    import torch
    sys.path.insert(0, PV + '/seedvc'); os.chdir(PV + '/seedvc'); os.environ['HF_HUB_OFFLINE'] = '1'
    from seed_vc_wrapper import SeedVCWrapper
    vc = SeedVCWrapper()
    def last(g):
        full = None
        try:
            for _, full in g: pass
        except StopIteration as e: full = e.value
        if isinstance(full, tuple): full = full[-1]
        return full
    for j in jobs:
        o = outp(j)
        if os.path.exists(o): continue
        try:
            torch.manual_seed(1); f0 = j['model'] == 'seedf0'
            y = np.asarray(last(vc.convert_voice(padded(j), refp(j['voice']), diffusion_steps=30, f0_condition=f0, auto_f0_adjust=True, stream_output=True))).squeeze()
            sf.write(o, y, 44100 if f0 else 22050); n += 1; print('ok', j['model'], j['src_id'], j['voice'], round(time.time() - t0), flush=True)
        except Exception: print('FAIL', j['model'], j['src_id'], j['voice'], traceback.format_exc()[-300:], flush=True)
elif fam == 'openvoice':
    import torch, torchaudio
    sys.path.insert(0, Z + '/repos/OpenVoice'); sys.path.append(Z + '/zenv/lib/python3.12/site-packages'); from openvoice.api import ToneColorConverter
    def load_(p, *a, **k):
        y, sr = sf.read(str(p), dtype='float32', always_2d=True); return torch.from_numpy(y.T.copy()), sr
    torchaudio.load = load_
    ck = glob.glob(Z + '/hf/hub/models--myshell-ai--OpenVoiceV2/snapshots/*/converter')[0]
    tc = ToneColorConverter(ck + '/config.json', device='cuda', enable_watermark=False); tc.load_ckpt(ck + '/checkpoint.pth')
    tse = {v: tc.extract_se([refp(v)]) for v in voices}
    for j in jobs:
        o = outp(j)
        if os.path.exists(o): continue
        try:
            s = padded(j); tc.convert(audio_src_path=s, src_se=tc.extract_se([s]), tgt_se=tse[j['voice']], output_path=o, message=''); n += 1; print('ok openvoice', j['src_id'], j['voice'], round(time.time() - t0), flush=True)
        except Exception: print('FAIL openvoice', j['src_id'], j['voice'], traceback.format_exc()[-300:], flush=True)
elif fam == 'knnvc':
    import torch, torchaudio
    def _load(p, *a, **k):
        y, sr = sf.read(str(p), dtype='float32', always_2d=True); return torch.from_numpy(y.T.copy()), sr
    torchaudio.load = _load; os.environ['TORCH_HOME'] = Z + '/torch'; torch.hub.set_dir(Z + '/torch/hub')
    k = torch.hub.load('bshall/knn-vc', 'knn_vc', prematched=True, trust_repo=True, pretrained=True, device='cuda'); cache = {}
    for j in jobs:
        o = outp(j)
        if os.path.exists(o): continue
        try:
            if j['voice'] not in cache: cache[j['voice']] = k.get_matching_set([refp(j['voice'], True)])
            w = k.match(k.get_features(padded(j)), cache[j['voice']], topk=4); sf.write(o, w.cpu().numpy(), 16000); n += 1; print('ok knnvc', j['src_id'], j['voice'], flush=True)
        except Exception: print('FAIL knnvc', j['src_id'], j['voice'], traceback.format_exc()[-300:], flush=True)
elif fam == 'praat':
    import parselmouth
    from parselmouth.praat import call
    prof = {}
    for v in voices:   # target median f0 from the reference; formant ratio from gender (source clips are one female voice, about 220 Hz)
        s = parselmouth.Sound(refp(v)); f0 = call(s.to_pitch(), 'Get quantile', 0, 0, 0.5, 'Hertz'); prof[v] = (1.0 if voices[v]['gender'] == 'F' else 0.86, float(f0))
    for j in jobs:
        o = outp(j)
        if os.path.exists(o): continue
        try:
            snd = parselmouth.Sound(padded(j)); r, m = prof[j['voice']]
            out = call(snd, 'Change gender', 75, 600, r, m, 1.0, 1.0); sf.write(o, out.values.T.squeeze(), int(out.sampling_frequency)); n += 1; print('ok praat', j['src_id'], j['voice'], flush=True)
        except Exception: print('FAIL praat', j['src_id'], j['voice'], traceback.format_exc()[-300:], flush=True)
elif fam == 'eqmatch':
    # NO model: the source noise is kept as is; only a high-shelf (4 kHz) is applied so the high/low balance follows the target voice's reference
    import scipy.signal as ss
    def hl(y, sr):
        f, p = ss.welch(y, sr, nperseg=2048); lo = p[(f > 100) & (f < 4000)].sum(); hi = p[(f >= 4000) & (f < 10000)].sum(); return 10 * np.log10(hi / lo + 1e-12)
    rs = {}
    ref_so = None
    for j in jobs:
        o = outp(j)
        if os.path.exists(o): continue
        try:
            if j['voice'] not in rs: y, sr = sf.read(refp(j['voice']), dtype='float32'); rs[j['voice']] = hl(y, sr)
            y, sr = sf.read(f"{V}/src/{j['wav']}", dtype='float32'); y = y if y.ndim == 1 else y.mean(1)
            # River reference balance (same for all sources): measured once from the source clip of the same job is wrong for noise; use a fixed River speech balance from its ref
            if ref_so is None: yr, srr = sf.read(os.path.expanduser('~/kamal/sound-out-refresh/river_refA.wav'), dtype='float32'); ref_so = hl(yr if yr.ndim == 1 else yr.mean(1), srr)
            g = float(np.clip(rs[j['voice']] - ref_so, -6, 6))
            # high shelf via FFT-domain smooth gain
            Y = np.fft.rfft(y); fr = np.fft.rfftfreq(len(y), 1 / sr); w = 1 / (1 + np.exp(-(fr - 4000) / 600)); Y = Y * (10 ** (g / 20 * w))
            sf.write(o, np.fft.irfft(Y, len(y)).astype('float32'), sr); n += 1; print('ok eqmatch', j['src_id'], j['voice'], round(g, 1), flush=True)
        except Exception: print('FAIL eqmatch', j['src_id'], j['voice'], traceback.format_exc()[-300:], flush=True)
print('DONE', fam, n, round(time.time() - t0), flush=True)
