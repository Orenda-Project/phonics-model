"""Sound id tables: Sound Out id <-> speaker id (47), weak sounds, classes, bands, licence flags."""
# speaker sid -> Sound Out id (None = no Sound Out sound with that identity)
SPK2SO = {
 'stop-p':'p','stop-b':'b','stop-t':'t','stop-d':'d','stop-ck':'k','stop-g':'g','stop-j':'j','digraph-ch':'ch',
 'cons-w':'w','cons-y':'y','extra-qu':'kw','extra-x':'ks','cons-f':'f','cons-s':'s','digraph-sh':'sh',
 'digraph-th-quiet':'th','cons-v':'v','cons-z':'z','digraph-th-voiced':'dh','digraph-zh':None,'cons-h':'h',
 'cons-m':'m','cons-n':'n','digraph-ng':'ng','cons-l':'l','cons-r':'r',
 'short-a':'a','short-e':'e','short-i':'i','short-o':'o','short-u':'u','short-oo':'uh',
 'long-a':'ey','long-e':'iy','long-i':'ay','long-o':'ow','long-oo':'uw',
 'aw-au':'ao','oi-oy':'oy','ow-ou':'aw','r-ar':'aa-r','r-or':'ao','r-er':'er','r-ear':None,'r-air':'eh-r',
 'schwa':None,'r-ure':None}
# note: Sound Out ao (fork) = the long open o sound; it stands for both aw-au (saw) and r-or (fork); no ear-correct take exists
SO2SPK = {}
for k,v in SPK2SO.items():
    if v and v not in SO2SPK: SO2SPK[v]=k
SO2SPK['ng-k']=None   # Sound Out only ("nk" as in bank): no speaker id
SO_EXCLUDED = ['ao','aa-r','f']   # no ear-correct take (RECORDING-REQUEST 2026-12-15)
WEAK_SPK = ['stop-p','stop-ck','stop-g','cons-w','extra-qu','cons-f','cons-s','digraph-sh','digraph-th-quiet','cons-v','cons-z',
            'digraph-th-voiced','digraph-zh','cons-h','digraph-ng','cons-l','cons-r','r-air']
CLASS = {}   # speaker sid -> class used for recipe and checks
for s in ['stop-p','stop-b','stop-t','stop-d','stop-ck','stop-g','stop-j','digraph-ch','extra-qu','extra-x']: CLASS[s]='stop'
for s in ['cons-f','cons-s','digraph-sh','digraph-th-quiet']: CLASS[s]='unvoiced_fric'
CLASS['cons-h']='h'
for s in ['cons-v','cons-z','digraph-th-voiced','digraph-zh']: CLASS[s]='voiced_fric'
for s in ['cons-m','cons-n','digraph-ng','cons-l','cons-r','cons-w','cons-y']: CLASS[s]='sonorant'
for s,v in SPK2SO.items(): CLASS.setdefault(s,'vowel')
UNVOICED = {'stop-p','stop-t','stop-ck','digraph-ch','cons-f','cons-s','digraph-sh','digraph-th-quiet','cons-h'}   # no voicing expected
VOICED = {'cons-v','cons-z','digraph-th-voiced','digraph-zh','cons-m','cons-n','digraph-ng','cons-l','cons-r','cons-w','cons-y','stop-b','stop-d','stop-g','stop-j'} | {s for s,c in CLASS.items() if c=='vowel'}
# per-class recipe from round 5: (model, f0)
RECIPE = {'stop':'seed','unvoiced_fric':'seed','h':'seed','vowel':'seed','voiced_fric':'seedf0','sonorant':'openvoice'}
# duration bands (s): stops/stop-like 0.25-0.5 ; continuants 0.5-0.9 ; h 0.35-0.6 (inventory)
def band(spk):
    c=CLASS[spk]
    if c=='stop': return (0.25,0.5)
    if c=='h': return (0.35,0.6)
    return (0.5,0.9)
