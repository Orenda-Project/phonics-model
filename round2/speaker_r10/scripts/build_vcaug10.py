"""Isolated rows from the 107 ear-approved voice-converted takes (round2/vc_aug/approved.jsonl, read-only). Speaker = the matching VCTK speaker (vctk_pXXX) that is already in the speaker table, flag 250 (alone).
INTERNAL TIER (licence flags: river_voice_open_terms, teacher_derived_converted, elevenlabs_tts_origin, gpl_kaggle). usage: build_vcaug10.py OUTDIR REP -> OUTDIR/metadata_vcaug.csv"""
import sys, os, json, numpy as np, soundfile as sf, librosa
OUT, REP = sys.argv[1], int(sys.argv[2]); R = os.path.expanduser("~/kamal/phonics-model"); V = f"{R}/round2/vc_aug"
ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); rows = []
for l in open(f"{V}/approved.jsonl"):
    r = json.loads(l)
    if r["sound_spk"] not in ids: print("skip", r["take_id"], r["sound_spk"]); continue
    y, sr = sf.read(f"{V}/{r['wav']}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    e = np.abs(y) > 0.02 * np.abs(y).max(); ix = np.where(e)[0]; y = y[max(0, ix[0] - 900): ix[-1] + 1300]
    y = y / (np.abs(y).max() + 1e-9) * 0.9; fo = int(.02 * 22050); y[-fo:] *= np.linspace(1, 0, fo)
    fn = "vcaug_" + r["take_id"].replace(".", "_") + ".wav"; sf.write(f"{OUT}/wavs/{fn}", y, 22050, subtype="PCM_16")
    s = ids[r["sound_spk"]]; row = " ".join(map(str, s[:2] + [250, 0] + s[2:]))
    for _ in range(REP): rows.append(f"{fn}|vctk_{r['target_voice']['vctk_id']}|{row}")
open(f"{OUT}/metadata_vcaug.csv", "w").write("\n".join(rows) + "\n"); print(len(rows), "rows")
