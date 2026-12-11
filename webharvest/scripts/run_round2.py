import sys,os,json,re,unicodedata
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import process
L={"a":"short-a","e":"short-e","i":"short-i","o":"short-o","u":"short-u","b":"stop-b","c":"stop-ck","ck":"stop-ck","k":"stop-ck","d":"stop-d","f":"cons-f","g":"stop-g","h":"cons-h","j":"stop-j",
"l":"cons-l","m":"cons-m","n":"cons-n","p":"stop-p","qu":"extra-qu","r":"cons-r","s":"cons-s","t":"stop-t","v":"cons-v","w":"cons-w","x":"extra-x","y":"cons-y","z":"cons-z",
"ch":"digraph-ch","sh":"digraph-sh","ng":"digraph-ng"}
def last(fn): return os.path.splitext(fn.split("__")[-1])[0]
BZ=dict(L,**{"th":"digraph-th-quiet","ai":"long-a","ee":"long-e","igh":"long-i","oa":"long-o","oo":"short-oo","ooo":"long-oo","ow":"ow-ou","oi":"oi-oy","ear":"r-ear","air":"r-air","ure":"r-ure",
"er":"schwa","ur":"r-er","ar":"r-ar","or":"r-or","au":"aw-au","aw":"aw-au","ay":"long-a","a-e":"long-a","ea":"long-e","e-e":"long-e","i-e":"long-i","ie":"long-i","o-e":"long-o","oe":"long-o","oy":"oi-oy","ou":"ow-ou","ir":"r-er"})
def bz_map(fn):
    k=last(fn).lower(); p5="Phase5" in fn
    if k in BZ and not (k in("a","e","i","o","u") and p5): return [(BZ[k],("phase5 " if p5 else "")+k,"spk_w101")]
PE=dict(L,**{"ai":"long-a","ee":"long-e","ie":"long-i","oa":"long-o","or":"r-or","book":"short-oo","moon":"long-oo","this":"digraph-th-voiced","three":"digraph-th-quiet","ar":"r-ar","er":"r-er","oi":"oi-oy","ou":"ow-ou","ue":"long-oo"})
def pe_map(fn):
    k=last(fn).lower(); return [(PE[k],k,"spk_w102")] if k in PE else None
def pe_pick(fn,segs):
    if len(segs)==6: return [s for i,s in enumerate(segs) if i!=2]
    if len(segs)==7: return [s for i,s in enumerate(segs) if i not in(2,3)]
    if len(segs)==5: return [s for i,s in enumerate(segs) if i!=2]
    return None
LN={"b":["stop-b"],"d":["stop-d"],"f":["cons-f"],"g":["stop-g"],"h":["cons-h"],"j":["cons-y"],"k":["stop-ck"],"ks":["extra-x"],"kw":["extra-qu"],"l":["cons-l"],"m":["cons-m"],"n":["cons-n"],"p":["stop-p"],"r":["cons-r"],"s":["cons-s"],"t":["stop-t"],"v":["cons-v"],"w":["cons-w"],"z":["cons-z"],
"aɪ":["long-i"],"aʊ":["ow-ou"],"dʒ":["stop-j"],"e":["short-e"],"eɪ":["long-a"],"iː":["long-e"],"tʃ":["digraph-ch"],"uː":["long-oo"],"æ":["short-a"],"ð":["digraph-th-voiced"],"ŋ":["digraph-ng"],"ɑː":["r-ar"],"ɒ":["short-o"],"ɔɪ":["oi-oy"],"ɔː":["aw-au","r-or"],"əʊ":["long-o"],"ɜː":["r-er"],"ɪ":["short-i"],"ɪə":["r-ear"],"ʃ":["digraph-sh"],"ʊ":["short-oo"],"ʌ":["short-u"],"ʒ":["digraph-zh"],"θ":["digraph-th-quiet"]}
def ln_map(fn):
    k=unicodedata.normalize("NFC",re.sub(r"\.wav$","",fn.replace("audio__","")).split(" as in ")[0])
    return [(s,k,"spk_w103") for s in LN.get(k,[])] or None
def od_map(fn):
    m=re.match(r"(\w+)-sound\.mp3$",fn); return [(L[m.group(1)],m.group(1),"spk_w104")] if m and m.group(1) in L else None
def jy_map(fn):
    k=last(fn); return [(L[k],k,"spk_w105")] if k in L and "soundletter" in fn else None
OO={"a":["short-a"],"ai":["long-a"],"ar":["r-ar"],"air":["r-air"],"b_alt1":["stop-b"],"ch":["digraph-ch"],"d_alt1":["stop-d"],"e":["short-e"],"ee":["long-e"],"eer":["r-ear"],"f":["cons-f"],"g_alt2":["stop-g"],"h":["cons-h"],"i_alt3":["short-i"],"igh":["long-i"],"j":["stop-j"],"k":["stop-ck"],"Ks_new":["extra-x"],"Kw_new":["extra-qu"],"l_alt2":["cons-l"],"m":["cons-m"],"n":["cons-n"],"ng_alt1":["digraph-ng"],"o_alt1":["short-o"],"oa":["long-o"],"oo_l_alt12":["long-oo"],"oo_s":["short-oo"],"or":["r-or","aw-au"],"oi":["oi-oy"],"ow":["ow-ou"],"p":["stop-p"],"r_alt3":["cons-r"],"s":["cons-s"],"sh":["digraph-sh"],"t":["stop-t"],"th":["digraph-th-quiet"],"th_v":["digraph-th-voiced"],"u":["short-u"],"ur":["r-er"],"yoor":["r-ure"],"v":["cons-v"],"w":["cons-w"],"y":["cons-y"],"z":["cons-z"],"zh":["digraph-zh"],"schwa_er":["schwa"]}
def oo_map(fn):
    k=fn[:-4]; return [(s,k,"spk_w106") for s in OO[k]] if k in OO else None
def src(dir,label,accent,lic,mp,open_=False,**kw):
    return dict(dir=dir,label=label,accent=accent,has_word=False,multi="repeat",licence=lic,map=mp,rawroot="raw2",clipsroot="clips2",round=2,open=open_,
      url=lambda fn,dir=dir:"see sources.csv row; file "+fn,**kw)
SOURCES={
 "bz":src("bz","GitHub Tabishsohail/buzzphonics","UK","repo MIT; audio terms not separately stated",bz_map),
 "pe":src("pe","GitHub yougotwill/phonics-esl","unknown","none stated",pe_map,pick=pe_pick),
 "ln":src("ln","GitHub Masoud-EAL/LearntoRead","British","none stated (GitHub: Other)",ln_map),
 "od":src("od","GitHub OddbeakerLLC/phonics-speed-challenge","unknown","repo GPL-2.0; audio terms not separately stated",od_map),
 "jy":src("jy","GitHub joy48poop/letter-sounds","unknown","none stated",jy_map),
}
SOURCES["oo"]=src("oo","Oxford Owl Phonics: Sounds (phonemes)","UK","none stated; (c) Oxford University Press",oo_map)
SOURCES["oo"]["url"]=lambda fn:"https://cdn.oxfordowl.co.uk/2016/05/05/20/22/32/561/20097_content/assets/sounds/"+fn
SOURCES["bz"]["url"]=lambda fn:"https://github.com/Tabishsohail/buzzphonics/tree/main/"+fn.replace("__","/")
SOURCES["pe"]["url"]=lambda fn:"https://github.com/yougotwill/phonics-esl/tree/master/"+fn.replace("__","/")
SOURCES["ln"]["url"]=lambda fn:"https://github.com/Masoud-EAL/LearntoRead/tree/main/"+fn.replace("__","/")
SOURCES["od"]["url"]=lambda fn:"https://github.com/OddbeakerLLC/phonics-speed-challenge/tree/main/"+fn
SOURCES["jy"]["url"]=lambda fn:"https://github.com/joy48poop/letter-sounds/tree/main/"+fn.replace("__","/")
for k in sys.argv[1:]: process.run(k,SOURCES)
