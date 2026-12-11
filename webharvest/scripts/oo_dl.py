import re,os,time,urllib.request
UA="Mozilla/5.0 (compatible; audio-research-client/0.1)"
B="https://cdn.oxfordowl.co.uk/2016/05/05/20/22/32/561/20097_content/"
x=urllib.request.urlopen(urllib.request.Request(B+"assets/xml/phonics.xml",headers={"User-Agent":UA})).read().decode("utf8","ignore")
names=re.findall(r'sound1="assets/sounds/([^"]+\.mp3)"',x)
d=os.path.expanduser("~/kamal/phonics-model/webharvest/raw2/oo"); os.makedirs(d,exist_ok=True)
for n in names:
    o=f"{d}/{n}"
    if os.path.exists(o): continue
    try: open(o,"wb").write(urllib.request.urlopen(urllib.request.Request(B+"assets/sounds/"+n,headers={"User-Agent":UA}),timeout=30).read())
    except Exception as e: print("ERR",n,e)
    time.sleep(2)
print(len(os.listdir(d)),"files",names)
