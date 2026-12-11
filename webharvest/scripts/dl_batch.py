"""dl_batch.py SRC : download files for one source into raw/SRC/ with a pause between requests.
Lists: wiki (from wm_files.json), rn (Read Naturally page scrape), ghls, ghss."""
import sys,os,re,json,time,urllib.request,urllib.parse
UA="Mozilla/5.0 (compatible; audio-research-client/0.1)"
src=sys.argv[1]; pause=float(sys.argv[2]) if len(sys.argv)>2 else 2.0
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":UA}),timeout=40).read()
items=[]
if src=="wiki":
    for d in json.load(open("wm_files.json")):
        items.append((d["sid"]+"__"+os.path.basename(d["url"]),d["url"]))
elif src=="rn":
    h=get("https://readnaturally.com/phonics-sounds").decode("utf8","ignore")
    for m in dict.fromkeys(re.findall(r'["\']([^"\'\s]+?\.mp3)["\']',h)):
        u=urllib.parse.urljoin("https://readnaturally.com/phonics-sounds",m); items.append((os.path.basename(u),u))
elif src=="ghls":
    for c in "abcdefghijklmnopqrstuvwxyz":
        items.append((c+".ogg",f"https://raw.githubusercontent.com/bblodget/Letter_Sounds/main/sounds/{c}.ogg"))
elif src=="ghss":
    for c in "abcdefghijklmnopqrstuvwxyz":
        items.append((c+".mp3",f"https://raw.githubusercontent.com/Viral169/SoundScript-Alphabet-Sound-Kit/main/sounds/{c}.mp3"))
if src=="polyu":
    for n in "EEEE CAP_I SHORT_U LONG_U EAR EI E SCHWA IR OR OO-ER OI OH AE UP LONG_A BACK_A AIR AI AU P B T D CH DZ K G F V TH_UV TH_V S Z SH ZH M N NG H L R W J".split():
        items.append((n+".mp3","https://elc.polyu.edu.hk/sounds/pron/ipa/"+n+".mp3"))
if src=="ncl":
    for n in ["vowelGD1","vowelGD3","vowelGD4","vowelGD5","vowelGD6","vowelGD8","vowelGD13","vowelGD14","vowelGDschwa","vowelGDbird","vowelGDbit","vowelGDhorseshoe"]:
        for g in (n,n.replace("GD","GK")): items.append((g+".mp4","https://teaching.ncl.ac.uk/ipa/video/"+g+".mp4"))
if src=="jbd":
    JB={"b":"stop-b","d":"stop-d","g":"stop-g","f":"cons-f","v":"cons-v","θ":"digraph-th-quiet","ð":"digraph-th-voiced","s":"cons-s","z":"cons-z","ʃ":"digraph-sh","ʒ":"digraph-zh","ɹ":"cons-r","l":"cons-l","m":"cons-m","n":"cons-n","ŋ":"digraph-ng","j":"cons-y","i":"long-e","ɪ":"short-i","ʊ":"short-oo","u":"long-oo","ɛ":"short-e","ə":"schwa","ɜ":"r-er","ʌ":"short-u","ɔ":"aw-au","æ":"short-a","ɑ":"r-ar","ɒ":"short-o"}
    jm=json.load(open("scripts/jbd_map.json"))
    for sym in JB:
        if sym in jm: items.append((jm[sym]+".wav","https://jbdowse.com/ipa/s/"+jm[sym]+".wav"))
os.makedirs(f"raw/{src}",exist_ok=True)
for name,u in items:
    p=f"raw/{src}/{name}"
    if os.path.exists(p) and os.path.getsize(p)>0: continue
    for a in range(4):
        try: open(p,"wb").write(get(u)); break
        except Exception as e:
            print("retry",name,e); time.sleep(15*(a+1))
    time.sleep(pause)
print(src,len(os.listdir(f"raw/{src}")),"files")
