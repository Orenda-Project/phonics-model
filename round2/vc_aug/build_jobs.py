"""Spark: assemble sources.jsonl (Sound Out approved + web human references) and jobs.json (source x voice x model)."""
import json, os, sys, librosa, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ids import *
H = os.path.expanduser('~/kamal/phonics-model'); V = H + '/round2/vc_aug'
rows = [json.loads(l) for l in open(V + '/src/sources_so.jsonl')]
man = json.load(open(H + '/page_r9b/man.json'))
no_so = [s for s in SPK2SO if SPK2SO[s] is None or SPK2SO[s] in SO_EXCLUDED]
web_set = sorted(set(no_so) | set(WEAK_SPK))
for spk in web_set:
    y, sr = sf.read(f'{H}/page_r9b/ref/{spk}.wav', dtype='float32'); y = y if y.ndim == 1 else y.mean(1)
    y = librosa.resample(y, orig_sr=sr, target_sr=44100); sf.write(f'{V}/src/web_{spk}.wav', y, 44100)
    rs = man[spk]['ref_src']
    rows.append(dict(src_id='web_' + spk, origin='web_ref', so_id=SPK2SO.get(spk), spk_id=spk, clip_id=None, dur=round(len(y) / 44100, 3), so_src='page_r9b/ref (' + rs + ')',
                     licence_flags=['web_unverified_licence', 'web_readnaturally' if rs == 'wh_r001' else 'web_phonetician_site'], class_=CLASS[spk], wav=f'web_{spk}.wav'))
voices = [v['voice'] for v in json.load(open(V + '/voices/voices.json'))]
EXTRA_SPK = {'cons-f', 'cons-s', 'digraph-sh', 'digraph-th-quiet', 'cons-h', 'stop-p', 'stop-ck'}
jobs = []
for r in rows:
    spk = r['spk_id']; cls = r['class_'] if spk is None else CLASS[spk]
    if spk is None: cls = 'stop'   # ng-k: plain Seed-VC
    primary = RECIPE[cls]
    models = [primary]
    if spk in EXTRA_SPK: models += ['knnvc', 'praat', 'eqmatch']
    for v in voices:
        for m in models: jobs.append(dict(src_id=r['src_id'], voice=v, model=m, wav=r['wav'], spk_id=spk, cls=cls))
with open(V + '/sources.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
json.dump(jobs, open(V + '/jobs.json', 'w'))
import collections; print(len(rows), 'sources', len(jobs), 'jobs', collections.Counter(j['model'] for j in jobs), 'no-SO speaker sounds:', no_so)
