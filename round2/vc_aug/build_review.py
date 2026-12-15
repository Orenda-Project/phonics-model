"""Spark: build the ONE-file ear review page (audio inlined as base64 mono mp3 64 kbps). Usage: build_review.py <out.html> [max_clips]"""
import os, sys, json, base64, subprocess, html, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ids import *
V = os.path.expanduser('~/kamal/phonics-model/round2/vc_aug'); FF = os.path.expanduser('~/kamal/bin/ffmpeg')
OUT = sys.argv[1]; MAXC = int(sys.argv[2]) if len(sys.argv) > 2 else 186
man = [json.loads(l) for l in open(V + '/manifest.jsonl')]
src = {r['src_id']: r for r in map(json.loads, open(V + '/sources.jsonl'))}
voices = {v['voice']: v for v in json.load(open(V + '/voices/voices.json'))}
# sound card text: (big letters, respelling, example word)
TXT = {'stop-p':('p','p','pig'),'stop-b':('b','b','bat'),'stop-t':('t','t','tap'),'stop-d':('d','d','dog'),'stop-ck':('k','k','kit'),'stop-g':('g','g','gap'),'stop-j':('j','j','jam'),'digraph-ch':('ch','ch','chip'),
 'cons-w':('w','w','wet'),'cons-y':('y','y','yes'),'extra-qu':('qu','kw','queen'),'extra-x':('x','ks','box'),'cons-f':('f','f','fan'),'cons-s':('s','s','sun'),'digraph-sh':('sh','sh','ship'),
 'digraph-th-quiet':('th','th','thin'),'cons-v':('v','v','van'),'cons-z':('z','z','zip'),'digraph-th-voiced':('th','th','feather'),'digraph-zh':('s','zh','treasure'),'cons-h':('h','h','hat'),
 'cons-m':('m','m','map'),'cons-n':('n','n','net'),'digraph-ng':('ng','ng','ring'),'cons-l':('l','l','leg'),'cons-r':('r','r','red'),'short-a':('a','a','cat'),'short-e':('e','e','bed'),'short-i':('i','i','pin'),
 'short-o':('o','o','hot'),'short-u':('u','u','cup'),'short-oo':('oo','oo','book'),'long-a':('ai','ay','rain'),'long-e':('ee','ee','seed'),'long-i':('igh','eye','kite'),'long-o':('oa','oh','boat'),
 'long-oo':('oo','oo','moon'),'aw-au':('aw','aw','saw'),'oi-oy':('oy','oy','coin'),'ow-ou':('ow','ow','cow'),'r-ar':('ar','ar','car'),'r-or':('or','or','fork'),'r-er':('er','er','bird'),
 'r-ear':('ear','eer','ear'),'r-air':('air','air','hair'),'schwa':('a','uh','sofa'),'r-ure':('ure','oor','cure'),'ng-k':('nk','nk','bank')}
# group clips by sound (speaker id; ng-k has none -> own key)
def key(r): return r['sound_spk'] or 'ng-k'
by = collections.defaultdict(list)
for r in man: by[key(r)].append(r)
def score(r):
    c = r['machine_checks']; so = r['source']['origin'] == 'sound_out'
    return (1 if r['machine_pass'] else 0, 1 if so else 0, c['v6'] if c['v6'] is not None else 0.5)
order = [s for s in WEAK_SPK if s in by] + [s for s in SPK2SO if s not in WEAK_SPK and s in by] + (['ng-k'] if 'ng-k' in by else [])
cards = []; vlist = sorted(voices)
for i, snd in enumerate(order):
    rs = by[snd]; weak = snd in WEAK_SPK; picks = []
    prefer = [vv for vv in vlist] if weak else vlist[i % 6:] + vlist[:i % 6]
    cand = {}
    for v in vlist:
        vr = sorted([r for r in rs if r['target_voice']['voice'] == v and r['model'] != 'eqmatch'], key=score, reverse=True)
        if vr: cand[v] = vr[0]
    if weak: picks = [cand[v] for v in vlist if v in cand]
    else:
        ok = [v for v in prefer if v in cand and cand[v]['machine_pass']]
        if ok: picks = [cand[ok[0]]]
        elif cand: picks = [max(cand.values(), key=score)]   # nothing passed: show the best failing one so a wrong machine verdict can be caught
    # reference clip: Sound Out source when there is one, else the public human reference
    so_src = [r for r in rs if r['source']['origin'] == 'sound_out']; ref_id = (so_src[0] if so_src else rs[0])['source']['src_id']
    noconv = [r for r in rs if r['model'] == 'eqmatch']
    if weak and noconv: picks.append(max(noconv, key=lambda r: (r['source']['origin'] == 'sound_out', r['machine_checks']['v6'] or 0)))
    cards.append(dict(snd=snd, weak=weak, ref=ref_id, picks=picks, any_pass=any(r['machine_pass'] for r in rs)))
# trim to budget: drop non-weak cards without a passing take first, then reduce
def nclips(cs): return sum(1 + len(c['picks']) for c in cs)
while nclips(cards) > MAXC:
    drop = [c for c in cards if not c['weak'] and not c['any_pass']] or [c for c in cards if not c['weak']]
    cards.remove(drop[-1])
def mp3(path):
    p = subprocess.run([FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', '44100', '-b:a', '64k', '-f', 'mp3', '-'], capture_output=True, check=True); return base64.b64encode(p.stdout).decode()
cache = {}
def audio(path):
    if path not in cache: cache[path] = mp3(path)
    return f'<audio controls preload="auto" src="data:audio/mpeg;base64,{cache[path]}"></audio>'
def vlabel(v, model=None):
    if model == 'eqmatch': return 'No conversion (level and tone only, same for every voice)'
    return f"Voice {int(v[1:])} ({'female' if voices[v]['gender'] == 'F' else 'male'})"
body = []; tot = 0
for c in cards:
    big, resp, word = TXT[c['snd']]; r0 = src[c['ref']]
    refnote = 'Correct reference' if r0['origin'] == 'sound_out' else 'Correct reference (public human clip, not from our app)'
    h = [f'<section class="card" data-sound="{c["snd"]}"><header><div class="big">{html.escape(big)}</div><div class="say">should say <b>/{html.escape(resp)}/</b> as in <b>{html.escape(word)}</b></div></header>']
    h.append(f'<div class="row ref"><div class="lab">{refnote}</div>{audio(V + "/src/" + r0["wav"])}</div>'); tot += 1
    for r in c['picks']:
        v = r['target_voice']['voice']; tid = r['take_id']; tot += 1
        h.append(f'<div class="row take" data-take="{tid}" data-voice="{vlabel(v, r["model"])}"><div class="lab">{vlabel(v, r["model"])}</div>{audio(V + "/" + r["wav"])}'
                 f'<div class="verd"><label><input type="radio" name="r_{tid}" value="c"> Correct</label><label><input type="radio" name="r_{tid}" value="w"> Wrong</label></div>'
                 '<div class="faults">' + ''.join(f'<label><input type="checkbox" value="{f}"> {f}</label>' for f in ('wrong sound', 'buzzy', 'robotic', 'too short', 'too long', 'noise')) + '</div>'
                 '<input type="text" class="cm" placeholder="comment (optional)"></div>')
    h.append('</section>'); body.append(''.join(h))
page = open(os.path.dirname(os.path.abspath(__file__)) + '/review_template.html').read().replace('%%CARDS%%', '\n'.join(body)).replace('%%N%%', str(tot))
open(OUT, 'w').write(page); print('cards', len(cards), 'clips', tot, 'bytes', len(page), 'weak first:', sum(c['weak'] for c in cards), 'dropped sounds:', sorted(set(order) - {c['snd'] for c in cards}))
json.dump([dict(snd=c['snd'], ref=c['ref'], takes=[r['take_id'] for r in c['picks']]) for c in cards], open(V + '/review_selection.json', 'w'), indent=1)
