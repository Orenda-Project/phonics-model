#!/usr/bin/env python3
"""Turn Kamal's pasted review text into approved.jsonl (the ONLY clips the speaker builder may train on).
Input lines (from the review page 'Copy review as text'):   sound | voice | take id | Correct/Wrong | faults | comment
Usage:  python3 apply_review.py review.txt [--manifest manifest.jsonl] [--out approved.jsonl] [--allow web_unverified_licence] [--strict]
  default: a clip is approved when the verdict is Correct. Clips whose source carries the flag 'web_unverified_licence' are held back
  unless you pass --allow web_unverified_licence (licence of those public clips is not verified). --strict also holds back clips ticked 'buzzy' or 'noise'.
  Every licence flag of the source travels into approved.jsonl (gpl_kaggle, cc_by_sa_commons, cc_by_chaski, elevenlabs_tts_origin, ...): the speaker builder decides what it may use.
Re-running with a new paste ADDS to approved.jsonl (latest verdict per take wins). Nothing is deleted: rejected lines go to review_log.jsonl."""
import sys, json, os, argparse, collections
ap = argparse.ArgumentParser(); ap.add_argument('review'); ap.add_argument('--manifest', default=None); ap.add_argument('--out', default=None)
ap.add_argument('--allow', action='append', default=[]); ap.add_argument('--strict', action='store_true'); a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); man_p = a.manifest or os.path.join(here, 'manifest.jsonl'); out_p = a.out or os.path.join(here, 'approved.jsonl')
man = {r['take_id']: r for r in map(json.loads, open(man_p))}
verdicts = {}; bad = []
for ln, line in enumerate(open(a.review, encoding='utf-8'), 1):
    parts = [p.strip() for p in line.rstrip('\n').split('|')]
    if len(parts) < 4 or parts[3].lower() not in ('correct', 'wrong'): 
        if line.strip() and not line.startswith('('): bad.append((ln, 'not a review line'))
        continue
    sound, voice, take, verdict = parts[:4]; faults = [f.strip() for f in (parts[4] if len(parts) > 4 else '').split(',') if f.strip()]; comment = '|'.join(parts[5:]) if len(parts) > 5 else ''
    if take not in man: bad.append((ln, 'unknown take id ' + take)); continue
    verdicts[take] = dict(sound=sound, voice=voice, verdict=verdict.capitalize(), faults=faults, comment=comment)
old = {}
if os.path.exists(out_p): old = {r['take_id']: r for r in map(json.loads, open(out_p))}
held = []; n_new = 0
with open(os.path.join(os.path.dirname(os.path.abspath(out_p)), 'review_log.jsonl'), 'a') as lg:
    for t, v in verdicts.items(): lg.write(json.dumps(dict(take_id=t, **v)) + '\n')
for t, v in verdicts.items():
    r = man[t]; why = None
    if v['verdict'] != 'Correct': why = 'verdict wrong'
    else:
        blocked = [f for f in ('web_unverified_licence',) if f in r['licence_flags'] and f not in a.allow]
        if blocked: why = 'licence flag held back: ' + ','.join(blocked)
        elif a.strict and set(v['faults']) & {'buzzy', 'noise'}: why = 'strict: ' + ','.join(v['faults'])
    if why:
        old.pop(t, None)   # a later Wrong verdict withdraws an earlier approval
        held.append((t, why)); continue
    if t not in old: n_new += 1
    old[t] = dict(r, approved=True, review=dict(verdict=v['verdict'], faults=v['faults'], comment=v['comment']))
with open(out_p, 'w') as f:
    for r in old.values(): f.write(json.dumps(r) + '\n')
c = collections.Counter((r['sound_spk'] or r['sound_so'], r['target_voice']['voice']) for r in old.values())
print(f'review lines used {len(verdicts)}; approved total {len(old)} (new {n_new}); held back {len(held)}; bad lines {len(bad)}')
for t, w in held:
    if not w.startswith('verdict wrong'): print('  held:', t, w)
for ln, w in bad[:10]: print('  line', ln, w)
print('approved per sound:', dict(collections.Counter(k[0] for k in c)))
print('flags in approved:', dict(collections.Counter(f for r in old.values() for f in r['licence_flags'])))
print('wrote', out_p)
