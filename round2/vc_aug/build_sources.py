"""Laptop: decode the ear-approved Sound Out clips (ph:<id>:pure) to 44.1 kHz mono wav + write sources_so.jsonl.
Usage: python3 build_sources.py <sound-out repo> <out dir>"""
import json, sys, os, subprocess
from ids import *
R = os.path.expanduser(sys.argv[1]); O = sys.argv[2]; os.makedirs(O, exist_ok=True)
idx = json.load(open(R + '/content/audio_index.json')); old = json.load(open(R + '/plan/audio-refresh/old_pure_index.json'))
by_ear = json.load(open(R + '/plan/audio-refresh/wired_by_ear.json'))
# licence flags stated in the brief (override / add)
GPL = {'ay', 'ow', 'oy', 'uh'}; COMMONS = {'th', 'dh', 'iy', 'er', 'z', 'ng'}; CHASKI = {'ch', 'j'}
rows = []
for so in idx['soundsV2']:
    if so in SO_EXCLUDED: continue
    c = idx['clips'][f'ph:{so}:pure']; src = c['src']; flags = []
    if so in GPL or so == 'ng-k': flags.append('gpl_kaggle')
    if so in COMMONS: flags.append('cc_by_sa_commons')
    if so in CHASKI: flags.append('cc_by_chaski')
    if src.startswith('v5/') or 'old-clip' in src or by_ear.get(so, {}).get('take') == 'old': flags.append('elevenlabs_tts_origin')
    if any(t in src for t in ('human', 'teacherword')) or (not flags): flags.append('teacher_derived_converted')
    flags.append('river_voice_open_terms')
    fn = f"{R}/app/public/audio/{c['id']}.ogg"
    out = f'{O}/so_{so}.wav'
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', fn, '-ac', '1', '-ar', '44100', out], check=True)
    rows.append(dict(src_id='so_' + so, origin='sound_out', so_id=so, spk_id=SO2SPK.get(so), clip_id=c['id'], dur=c['dur'], so_src=src,
                     licence_flags=sorted(set(flags)), class_=CLASS.get(SO2SPK.get(so)) if SO2SPK.get(so) else 'stop', wav=f'so_{so}.wav'))
with open(O + '/sources_so.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
print(len(rows), 'sources; no speaker id:', [r['so_id'] for r in rows if not r['spk_id']])
