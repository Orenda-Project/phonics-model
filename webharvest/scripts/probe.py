import sys,re,urllib.request,urllib.parse
UA="Mozilla/5.0 (compatible; audio-research-client/0.1)"
for u in sys.argv[1:]:
    try:
        r=urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":UA}),timeout=25)
        h=r.read().decode("utf8","ignore"); print("==",u,r.status,len(h))
    except Exception as e: print("==",u,"ERR",e); continue
    seen=set()
    for m in re.findall(r'''["'\(=\s]([^"'\s\(\)<>]+?\.(?:mp3|ogg|oga|wav|m4a|aac|webm|flac)(?:\?[^"'\s<>]*)?)''',h,re.I):
        a=urllib.parse.urljoin(u,m)
        if a not in seen: seen.add(a); print("A",a)
    print("title:",re.findall(r"<title>(.*?)</title>",h,re.S)[:1])
    for m in re.findall(r"(?i)(?:terms|licen[cs]e|copyright|creative commons)[^<]{0,150}",h)[:4]: print("L",m.strip()[:160])
