import sys,os,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import process
W=os.path.expanduser("~/kamal/phonics-model/webharvest")
RN={"B-Bell":"stop-b","D-Dog":"stop-d","F-Fan":"cons-f","G-Goat":"stop-g","H-Hat":"cons-h","J-Jam":"stop-j","_k-car":"stop-ck","_l-lock":"cons-l",
"_m-map":"cons-m","_n-net":"cons-n","P-Pen":"stop-p","_kw-quilt":"extra-qu","_r-rake":"cons-r","_s-sun":"cons-s","T-Top":"stop-t","_v-vase":"cons-v",
"_w-well":"cons-w","X-Fox":"extra-x","_y-yarn":"cons-y","_z-zip":"cons-z","_a-apple":"short-a","_e-elk":"short-e","_i-ill":"short-i","_o-ox":"short-o",
"_u-up":"short-u","_a-ace":"long-a","_e-eagle":"long-e","_i-ice":"long-i","_o-oak":"long-o","_oo-lute":"long-oo","SCHWA-what_1":"schwa",
"CH-Check":"digraph-ch","NG-Ring":"digraph-ng","SH-Ship":"digraph-sh","TH-Thin":"digraph-th-quiet","TH-The":"digraph-th-voiced","AIR-Chair_1":"r-air",
"AR-Jar_1":"r-ar","EAR-Hear2":"r-ear","ER-Herd_1":"r-er","OR-Fork2":"r-or","URE-Lure_1":"r-ure","AW-Hawk_1":"aw-au","OU-Cow_1":"ow-ou",
"OI-Coin_1":"oi-oy","OO-Boot_1":"long-oo","OO-Book_1":"short-oo"}
def rn_map(fn):
    k=fn[:-4]
    return (RN[k],k,"spk_r001") if k in RN else None
GH={"b":"stop-b","d":"stop-d","f":"cons-f","g":"stop-g","h":"cons-h","j":"stop-j","k":"stop-ck","l":"cons-l","m":"cons-m","n":"cons-n","p":"stop-p",
"q":"extra-qu","r":"cons-r","s":"cons-s","t":"stop-t","v":"cons-v","w":"cons-w","x":"extra-x","y":"cons-y","z":"cons-z","a":"short-a","e":"short-e","i":"short-i","o":"short-o","u":"short-u"}
def gh_map(spk):
    return lambda fn:(GH[fn[0]],fn[0],spk) if fn[0] in GH else None
WM=json.load(open(f"{W}/wm_files.json")) if os.path.exists(f"{W}/wm_files.json") else []
def wm_spk(a):
    # speaker labels by uploader field of the Commons file box; the names stay in wm_files.json on spark only
    a=a.lower(); keys=json.load(open(f"{W}/scripts/wm_speaker_keys.json")) if os.path.exists(f"{W}/scripts/wm_speaker_keys.json") else {}
    for k,lab in keys.items():
        if k in a: return lab
    return "spk_w005"
WMS={d["sid"]+"__"+os.path.basename(d["url"]):(d["sid"],d["title"],wm_spk(d["artist"])) for d in WM if d["sid"] and d["sid"]!="schwa2"}

PU={"EEEE":["long-e"],"CAP_I":["short-i"],"SHORT_U":["short-oo"],"LONG_U":["long-oo"],"EAR":["r-ear"],"EI":["long-a"],"E":["short-e"],"SCHWA":["schwa"],"IR":["r-er"],
"OR":["aw-au","r-or"],"OO-ER":["r-ure"],"OI":["oi-oy"],"OH":["long-o"],"AE":["short-a"],"UP":["short-u"],"LONG_A":["r-ar"],"BACK_A":["short-o"],"AIR":["r-air"],
"AI":["long-i"],"AU":["ow-ou"],"P":["stop-p"],"B":["stop-b"],"T":["stop-t"],"D":["stop-d"],"CH":["digraph-ch"],"DZ":["stop-j"],"K":["stop-ck"],"G":["stop-g"],
"F":["cons-f"],"V":["cons-v"],"TH_UV":["digraph-th-quiet"],"TH_V":["digraph-th-voiced"],"S":["cons-s"],"Z":["cons-z"],"SH":["digraph-sh"],"ZH":["digraph-zh"],
"M":["cons-m"],"N":["cons-n"],"NG":["digraph-ng"],"H":["cons-h"],"L":["cons-l"],"R":["cons-r"],"W":["cons-w"],"J":["cons-y"]}
def pu_map(fn):
    k=fn[:-4]; return [(s,k,"spk_p001") for s in PU[k]] if k in PU else None
NC={"1":["long-e"],"3":["short-e"],"4":["short-a"],"5":["r-ar"],"6":["aw-au","r-or"],"8":["long-oo"],"13":["short-o"],"14":["short-u"],"schwa":["schwa"],"bird":["r-er"],"bit":["short-i"],"horseshoe":["short-oo"]}
def nc_map(fn):
    m=re.match(r"vowel(GD|GK)(.+)\.mp4",fn)
    if not m or m.group(2) not in NC: return None
    return [(s,"IPA vowel video "+m.group(2),"spk_n001" if m.group(1)=="GD" else "spk_n002") for s in NC[m.group(2)]]
JB={"b":["stop-b"],"d":["stop-d"],"g":["stop-g"],"f":["cons-f"],"v":["cons-v"],"θ":["digraph-th-quiet"],"ð":["digraph-th-voiced"],"s":["cons-s"],"z":["cons-z"],"ʃ":["digraph-sh"],"ʒ":["digraph-zh"],"ɹ":["cons-r"],"l":["cons-l"],"m":["cons-m"],"n":["cons-n"],"ŋ":["digraph-ng"],"j":["cons-y"],"i":["long-e"],"ɪ":["short-i"],"ʊ":["short-oo"],"u":["long-oo"],"ɛ":["short-e"],"ə":["schwa"],"ɜ":["r-er"],"ʌ":["short-u"],"ɔ":["aw-au","r-or"],"æ":["short-a"],"ɑ":["r-ar"],"ɒ":["short-o"]}
_jm=json.load(open(f"{W}/scripts/jbd_map.json")) if os.path.exists(f"{W}/scripts/jbd_map.json") else {}
_jid={v:k for k,v in _jm.items()}
def jb_map(fn):
    sym=_jid.get(fn[:-4])
    return [(s,sym,"spk_j001") for s in JB[sym]] if sym in JB else None
SOURCES={
 "wiki":dict(dir="wiki",label="Wikimedia Commons IPA clips",accent="mixed/unstated",has_word=False,multi="repeat",licence="CC BY-SA 3.0 (one file is public domain; per-file box via API)",
   map=lambda fn:WMS.get(fn),url=lambda fn:next(d["url"] for d in WM if d["sid"]+"__"+os.path.basename(d["url"])==fn)),
 "rn":dict(dir="rn",label="Read Naturally Phonics Sounds",accent="US (unstated)",has_word=True,licence="none stated; footer: All rights reserved",
   map=rn_map,url=lambda fn:"https://readnaturally.com/userfiles/ckfiles/files/"+fn),
 "ghls":dict(dir="ghls",label="GitHub bblodget/Letter_Sounds",accent="unknown",has_word=False,multi="reject",licence="repo GPL-3.0; sounds folder licence not stated",
   map=gh_map("spk_g001"),url=lambda fn:"https://raw.githubusercontent.com/bblodget/Letter_Sounds/main/sounds/"+fn),
 "ghss":dict(dir="ghss",label="GitHub Viral169/SoundScript-Alphabet-Sound-Kit",accent="unknown",has_word=False,multi="reject",licence="none stated",
   map=gh_map("spk_g002"),url=lambda fn:"https://raw.githubusercontent.com/Viral169/SoundScript-Alphabet-Sound-Kit/main/sounds/"+fn),
 "polyu":dict(dir="polyu",label="PolyU ELC Sounds Pronunciation",accent="British",has_word=False,multi="reject",licence="none stated",map=pu_map,url=lambda fn:"https://elc.polyu.edu.hk/sounds/pron/ipa/"+fn),
 "ncl":dict(dir="ncl",label="Newcastle University IPA Online (audio from vowel videos)",accent="British (Newcastle/Griffith linguists)",has_word=False,multi="reject",licence="CC BY-NC 2.0 UK (site: 'may not use for commercial purposes')",map=nc_map,url=lambda fn:"https://teaching.ncl.ac.uk/ipa/video/"+fn),
 "jbd":dict(dir="jbd",label="jbdowse.com IPA Charts with Audio",accent="unstated (single phonetician)",has_word=False,multi="reject",licence="none stated; (c) Jonathan Dowse",map=jb_map,url=lambda fn:"https://jbdowse.com/ipa/s/"+fn),
}
for k in sys.argv[1:]: process.run(k,SOURCES)
