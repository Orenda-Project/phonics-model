"""Spark: pick 6 VCTK target voices (CC BY 4.0), cut clean 15 s refs (+30 s long ref for kNN-VC). Read-only on the VCTK zip."""
import zipfile, io, json, os, sys, numpy as np, soundfile as sf, librosa
Z = os.path.expanduser('~/kamal/phonics-model/round2/speaker_r10/data/vctk/VCTK-Corpus-0.92.zip')
OUT = os.path.expanduser('~/kamal/phonics-model/round2/vc_aug/voices'); os.makedirs(OUT, exist_ok=True)
VOICES = [('v1', 'p225', 'F', 'English, Southern England'), ('v2', 'p236', 'F', 'English, Manchester'), ('v3', 'p266', 'F', 'Irish, Athlone'),
          ('v4', 'p226', 'M', 'English, Surrey'), ('v5', 'p243', 'M', 'English, London'), ('v6', 'p263', 'M', 'Scottish, Aberdeen')]
z = zipfile.ZipFile(Z); names = set(z.namelist()); info = z.read('speaker-info.txt').decode()
def load(n):
    y, sr = sf.read(io.BytesIO(z.read(n)), dtype='float32'); y = y if y.ndim == 1 else y.mean(1)
    return librosa.resample(y, orig_sr=sr, target_sr=44100) if sr != 44100 else y
def trim(y):
    t, _ = librosa.effects.trim(y, top_db=35); return t
def snr(y):  # active-frame level vs noise-floor level (dB)
    r = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0] + 1e-9
    return 20 * np.log10(np.percentile(r, 90) / np.percentile(r, 5))
meta = []
for vid, spk, g, acc in VOICES:
    cands = []
    for k in range(3, 40):
        n = f'wav48_silence_trimmed/{spk}/{spk}_{k:03d}_mic1.flac'
        if n in names: cands.append(n)
    if not cands: cands = sorted(n for n in names if f'/{spk}/' in n and n.endswith('mic1.flac'))[:40]
    sc = []
    for n in cands[:30]:
        y = load(n); d = len(y) / 44100
        if 2.0 <= d <= 8: sc.append((snr(y), n, y))
    sc.sort(key=lambda t: -t[0]); sel = sc[:8]
    gap = np.zeros(int(0.25 * 44100), dtype='float32'); parts = []; used = []
    for s, n, y in sel:
        parts.append(trim(y)); used.append(n)
    ref = np.concatenate([x for p in parts[:3] for x in (p, gap)]); long = np.concatenate([x for p in parts for x in (p, gap)])
    while len(ref) / 44100 < 10 and len(parts) > 3: parts.pop(3)
    # target 15 s ref: add clips until >= 14 s, cap 20 s
    ref = np.zeros(0, dtype='float32'); i = 0
    while len(ref) / 44100 < 14 and i < len(sel):
        ref = np.concatenate([ref, trim(sel[i][2]), gap]); i += 1
    ref = ref[:int(20 * 44100)]; long = long[:int(40 * 44100)]
    sf.write(f'{OUT}/{vid}_{spk}_ref.wav', ref, 44100); sf.write(f'{OUT}/{vid}_{spk}_long.wav', long, 44100)
    meta.append(dict(voice=vid, vctk_id=spk, gender=g, accent=acc, ref=f'{vid}_{spk}_ref.wav', long=f'{vid}_{spk}_long.wav', ref_s=round(len(ref) / 44100, 1), long_s=round(len(long) / 44100, 1),
                     snr_db=round(float(np.mean([s for s, _, _ in sel])), 1), files=used, licence='CC BY 4.0 (VCTK, University of Edinburgh CSTR); attribution required'))
    print(meta[-1]['voice'], spk, g, meta[-1]['ref_s'], meta[-1]['long_s'], meta[-1]['snr_db'], flush=True)
json.dump(meta, open(OUT + '/voices.json', 'w'), indent=1)
