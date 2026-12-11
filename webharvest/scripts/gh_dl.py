"""gh_dl.py KEY owner/repo branch : download every audio file of a GitHub repo into raw2/KEY/ (flattened name = path with / -> __), 2 s pause."""
import sys,os,json,time,urllib.request,urllib.parse
UA="Mozilla/5.0 (compatible; audio-research-client/0.1)"
key,repo,br=sys.argv[1:4]; pre=sys.argv[4] if len(sys.argv)>4 else ''
t=json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{repo}/git/trees/{br}?recursive=1",headers={"User-Agent":UA})))
fs=[x["path"] for x in t["tree"] if x["path"].lower().endswith((".mp3",".m4a",".ogg",".wav",".aac",".oga")) and x.get("size",0)<2_000_000 and x["path"].startswith(pre)]
d=os.path.expanduser(f"~/kamal/phonics-model/webharvest/raw2/{key}"); os.makedirs(d,exist_ok=True)
for p in fs:
    out=f"{d}/{p.replace('/','__')}"
    if os.path.exists(out) and os.path.getsize(out)>0: continue
    for a in range(3):
        try:
            open(out,"wb").write(urllib.request.urlopen(urllib.request.Request(f"https://raw.githubusercontent.com/{repo}/{br}/{urllib.parse.quote(p)}",headers={"User-Agent":UA}),timeout=40).read()); break
        except Exception as e: time.sleep(10)
    time.sleep(2)
print(key,len(os.listdir(d)),"files")
