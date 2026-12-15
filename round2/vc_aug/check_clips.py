"""Spark (CPU): machine pre-filter + manifest.  NOT truth: only an ear review decides.
Usage: check_clips.py [out-dir-glob...]   -> checks.jsonl rows are appended for new clips; manifest.jsonl is rebuilt from checks.jsonl.
Checks: duration band (or +-15% of the source when the source itself is out of band), no clipping, harmonics-to-noise drop < 5 dB (voiced sounds),
voicing fraction (unvoiced sounds <= 0.15 or source+0.05; voiced sounds not devoiced), v6 verifier p(correct) >= 0.38 (threshold re-calibrated on the r9b ear review, 24/29 correct vs 3/18 wrong accepted); when the ear-approved source itself scores below 0.38 (v6 is known to under-rate it), a take passes if it is not more than 0.1 worse than the source (flag v6_relative)."""
import os, sys, json, glob
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np, soundfile as sf, parselmouth, pyloudnorm as pln, torch, librosa
V = os.path.expanduser('~/kamal/phonics-model/round2/vc_aug'); H = os.path.expanduser('~/kamal/phonics-model'); V6 = H + '/round2/listener_v6'
sys.path.insert(0, V); sys.path.insert(0, V6 + '/scripts'); sys.path.insert(0, V6 + '/export')
from ids import *
from lib6 import prep, load16, S2I
from scorer import load_scorer
torch.set_num_threads(4)
THR = 0.38
sc = load_scorer(V6 + '/export/listener_v6.pt', None, 'cpu')
src = {r['src_id']: r for r in map(json.loads, open(V + '/sources.jsonl'))}
voices = {v['voice']: v for v in json.load(open(V + '/voices/voices.json'))}
def mono(p):
    y, sr = sf.read(p, dtype='float32'); return (y if y.ndim == 1 else y.mean(1)), sr
def active(y, sr, floor=-40, margin=0.04):
    h = int(sr * 0.01); n = len(y) // h
    if n < 2: return 0, len(y)
    e = 20 * np.log10(np.sqrt((np.nan_to_num(y[:n * h]).reshape(n, h) ** 2).mean(1)) + 1e-9); idx = np.where(e > e.max() + floor)[0]
    if len(idx) == 0: return 0, len(y)
    m = int(margin * sr); return max(0, idx[0] * h - m), min(len(y), (idx[-1] + 1) * h + m)
def acoustics(y, sr):
    """-> hnr (mean over voiced frames, dB), voicing fraction over active frames"""
    snd = parselmouth.Sound(y.astype('float64'), sampling_frequency=sr)
    pit = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600); f0 = pit.selected_array['frequency']
    inten = snd.to_intensity(minimum_pitch=75, time_step=0.01); iv = inten.values[0]
    t = pit.xs(); it = inten.xs(); ia = np.interp(t, it, iv); act = ia > ia.max() - 35
    vf = float(((f0 > 0) & act).sum() / max(1, act.sum()))
    h = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75); hv = h.values[0]; ht = h.xs(); ha = np.interp(ht, it, iv) > ia.max() - 35
    ok = (hv > -100) & ha; hnr = float(hv[ok].mean()) if ok.sum() >= 3 else None
    return hnr, vf
def v6(y, sr, spk):
    if spk is None: return None
    import scipy.signal as ss
    from math import gcd
    g = gcd(16000, sr); y16 = ss.resample_poly(y, 16000 // g, sr // g).astype('float32')
    with torch.no_grad(): return float(sc.verify(torch.tensor(prep(y16))[None], torch.tensor([S2I[spk]]))[0])
meter_cache = {}
def lufs_norm(y, sr):
    z = np.concatenate([y, np.zeros(max(0, int(0.8 * sr) - len(y)), dtype='float32')]); L = pln.Meter(sr).integrated_loudness(z)
    g = -18 - L if np.isfinite(L) else 0.0; pk = np.abs(y).max() * 10 ** (g / 20)
    if pk > 0.97: g -= 20 * np.log10(pk / 0.97)
    return (y * 10 ** (g / 20)).astype('float32'), float(L)
# source stats
sstat = {}
for sid, r in src.items():
    y, sr = mono(f"{V}/src/{r['wav']}"); a, b = active(y, sr); yt = y[a:b]; hnr, vf = acoustics(yt, sr)
    spk = r['spk_id']; sstat[sid] = dict(dur=len(yt) / sr, hnr=hnr, vf=vf, v6=v6(yt, sr, spk))
done = set()
if os.path.exists(V + '/checks.jsonl'): done = {json.loads(l)['take_id'] for l in open(V + '/checks.jsonl')}
os.makedirs(V + '/final', exist_ok=True); n = 0
with open(V + '/checks.jsonl', 'a') as fo:
    for mdir in sorted(glob.glob(V + '/out/*')):
        model = os.path.basename(mdir); os.makedirs(f'{V}/final/{model}', exist_ok=True)
        for p in sorted(glob.glob(mdir + '/*.wav')):
            stem = os.path.basename(p)[:-4]; sid, voice = stem.split('__'); take = f'{sid}.{voice}.{model}'
            if take in done: continue
            try:
                r = src[sid]; spk = r['spk_id']; ss_ = sstat[sid]; y, sr = mono(p)
                raw_peak = float(np.abs(y).max()); clipfrac = float((np.abs(y) >= 0.99).mean())
                a, b = active(y, sr); yt = y[a:b]; dur = len(yt) / sr
                yn, L = lufs_norm(yt, sr); sf.write(f'{V}/final/{model}/{stem}.wav', yn, sr)
                hnr, vf = acoustics(yn, sr); pc = v6(yn, sr, spk)
                cls = r['class_'] if spk else 'stop'
                lo, hi = band(spk) if spk else (0.25, 0.5)
                src_out = not (lo <= ss_['dur'] <= hi)
                dur_ok = (lo <= dur <= hi) or (src_out and abs(dur / ss_['dur'] - 1) <= 0.15)
                clip_ok = raw_peak < 0.999 and clipfrac < 0.001
                unv = spk in UNVOICED if spk else False; vcd = spk in VOICED if spk else False
                drop = None if (hnr is None or ss_['hnr'] is None) else ss_['hnr'] - hnr
                voicing_ok = True; hnr_ok = True
                if unv: voicing_ok = vf <= max(0.15, (ss_['vf'] or 0) + 0.05)
                if vcd:
                    hnr_ok = drop is not None and drop < 5
                    voicing_ok = vf >= min(0.2 if cls == 'stop' else 0.5, 0.7 * (ss_['vf'] or 0))
                v6_ok = None if pc is None else pc >= THR
                if v6_ok is False and ss_["v6"] is not None and ss_["v6"] < THR and pc >= ss_["v6"] - 0.1: v6_ok = True; v6_rel = True   # the approved source itself is below the threshold: accept if not worse than the source
                else: v6_rel = False
                chk = dict(dur=round(dur, 3), dur_ok=dur_ok, long_source=src_out, clip_ok=clip_ok, raw_peak=round(raw_peak, 3), lufs_in=round(L, 1) if np.isfinite(L) else None,
                           hnr=None if hnr is None else round(hnr, 1), hnr_src=None if ss_['hnr'] is None else round(ss_['hnr'], 1), hnr_drop=None if drop is None else round(drop, 1), hnr_ok=hnr_ok,
                           voicing=round(vf, 2), voicing_src=round(ss_['vf'], 2), voicing_ok=voicing_ok, v6=None if pc is None else round(pc, 3), v6_src=None if ss_['v6'] is None else round(ss_['v6'], 3), v6_ok=v6_ok, v6_relative=v6_rel)
                mp = bool(dur_ok and clip_ok and hnr_ok and voicing_ok and (v6_ok is not False))
                row = dict(take_id=take, src_id=sid, voice=voice, model=model, wav=f'final/{model}/{stem}.wav', sr=sr, checks=chk, machine_pass=mp)
                fo.write(json.dumps(row) + '\n'); fo.flush(); n += 1
            except Exception as e:
                print('FAIL', p, repr(e)[:200], flush=True)
print('checked', n)
# manifest
rows = [json.loads(l) for l in open(V + '/checks.jsonl')]
with open(V + '/manifest.jsonl', 'w') as f:
    for c in rows:
        r = src[c['src_id']]; v = voices[c['voice']]; spk = r['spk_id']
        flags = sorted(set(r['licence_flags']) | {'vctk_cc_by_4_target_voice'})
        tier = 'C' if r['origin'] == 'web_ref' else ('A' if c['machine_pass'] else 'B')
        f.write(json.dumps(dict(take_id=c['take_id'], sound_so=r['so_id'], sound_spk=spk, source=dict(src_id=c['src_id'], origin=r['origin'], clip_id=r['clip_id'], note=r['so_src'], dur=r['dur']),
                                target_voice=dict(voice=c['voice'], vctk_id=v['vctk_id'], gender=v['gender'], accent=v['accent']), model=c['model'], cls=r['class_'],
                                voice_conversion={'eqmatch': 'none (source noise kept, high shelf only: voice identity NOT changed, control only)', 'praat': 'pitch+formant shift only (non-neural)'}.get(c['model'], 'neural speech-to-speech'), machine_checks=c['checks'], machine_pass=c['machine_pass'], licence_flags=flags, tier=tier, wav=c['wav'], approved=False)) + '\n')
print('manifest rows', len(rows))
