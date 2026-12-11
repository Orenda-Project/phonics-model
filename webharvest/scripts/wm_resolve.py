import json,urllib.request,urllib.parse,sys
UA="audio-research-client/0.1"
names="""Voiceless bilabial plosive|stop-p
Voiced bilabial plosive|stop-b
Voiceless alveolar plosive|stop-t
Voiced alveolar plosive|stop-d
Voiceless velar plosive|stop-ck
Voiced velar plosive|stop-g
Voiced palato-alveolar affricate|stop-j
Voiceless palato-alveolar affricate|digraph-ch
Voiced labio-velar approximant|cons-w
Palatal approximant|cons-y
Voiceless labiodental fricative|cons-f
Voiced labiodental fricative|cons-v
Voiceless alveolar sibilant|cons-s
Voiced alveolar sibilant|cons-z
Voiceless palato-alveolar sibilant|digraph-sh
Voiced palato-alveolar sibilant|digraph-zh
Voiceless dental fricative|digraph-th-quiet
Voiced dental fricative|digraph-th-voiced
Voiceless glottal fricative|cons-h
Bilabial nasal|cons-m
Alveolar nasal|cons-n
Velar nasal|digraph-ng
Alveolar lateral approximant|cons-l
Alveolar approximant|cons-r
Open front unrounded vowel|short-a
Near-close near-front unrounded vowel|short-i
Open-mid front unrounded vowel|short-e
Near-close near-back rounded vowel|short-oo
Open back rounded vowel|short-o
Open back unrounded vowel|r-ar
Open-mid back rounded vowel|aw-au
Open-mid back unrounded vowel|short-u
Open-mid central unrounded vowel|r-er
Mid-central vowel|schwa
Close front unrounded vowel|long-e
Close back rounded vowel|long-oo
Near-open central vowel|schwa2""".split("\n")
import time,re
out=[]
items=[l.split("|") for l in names]
t="|".join("File:"+n+".ogg" for n,_ in items)
u="https://en.wikipedia.org/w/api.php?action=query&format=json&prop=imageinfo&iiprop=url|extmetadata|size&titles="+urllib.parse.quote(t)
for attempt in range(5):
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":UA})));break
    except Exception as e: print(e); time.sleep(20)
sid_of={"File:"+n+".ogg":s for n,s in items}
for p in d["query"]["pages"].values():
    ii=p.get("imageinfo")
    if not ii: print("MISSING",p["title"]); continue
    ii=ii[0]; m=ii["extmetadata"]
    g=lambda k:re.sub("<[^>]+>","",(m.get(k) or {}).get("value","")).strip()
    url=ii["url"].split("?")[0]
    out.append(dict(sid=sid_of.get(p["title"]),title=p["title"],url=url,lic=g("LicenseShortName"),licurl=g("LicenseUrl"),artist=g("Artist")[:80],size=ii["size"]))
    print(out[-1]["sid"],p["title"],out[-1]["lic"],"|",out[-1]["artist"][:50],ii["size"])
json.dump(out,open("wm_files.json","w"),indent=1)
