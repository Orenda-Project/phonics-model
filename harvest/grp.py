"""Helper: count slot groups (runs of segments separated by gaps >= G) in a source. usage: python grp.py ID auto|LO HI G [-v]"""
import json, sys
S = json.load(open('segs/%s.json' % sys.argv[1])); W = json.load(open('words/%s.json' % sys.argv[1])); G = float(sys.argv[4])
if sys.argv[2] == 'auto':
    st = [w['t1'] for w in W if w['w'].startswith('started')]; en = [w['t0'] for w in W if w['w'].startswith(('excellent', 'well', 'bye'))]
    lo = st[0] + 0.2 if st else 0; hi = min([e for e in en if e > lo] or [1e9])
else: lo = float(sys.argv[2]); hi = float(sys.argv[3])
S = [s for s in S if lo <= s['t0'] <= hi]
groups, cur = [], []
for s in S:
    cur.append(s)
    if s['gap_after'] >= G: groups.append(cur); cur = []
if cur: groups.append(cur)
print(len(groups), 'groups in', round(lo, 1), round(hi, 1))
if '-v' in sys.argv:
    for g in groups: print(round(g[0]['t0'], 1), len(g), [round(x['t1'] - x['t0'], 2) for x in g])
