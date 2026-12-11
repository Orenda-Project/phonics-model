import re,json,html
h=open("/tmp/jbd.html",encoding="utf8").read()
out={}
for m in re.finditer(r"<p>([^<]{1,8})</p>\s*(<a></a>\s*)?((?:<button data-src=\"\d+\"></button>\s*)+)",h):
    sym=html.unescape(m.group(1)).strip()
    ids=re.findall(r'data-src="(\d+)"',m.group(3))
    alone = None if m.group(2) else ids[0]   # 4-button cells: first button = sound by itself; vowels: single button
    if len(ids)==4 or len(ids)==1:
        out.setdefault(sym,alone or ids[0])
print(len(out)); print(out)
json.dump(out,open("/tmp/jbd_map.json","w"),ensure_ascii=False)
