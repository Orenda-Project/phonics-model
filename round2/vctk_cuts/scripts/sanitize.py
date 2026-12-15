import json, sys
for p in sys.argv[1:]:
    good = []
    for l in open(p, errors="ignore"):
        l = l.strip("\x00 \n")
        if not l: continue
        try: json.loads(l); good.append(l)
        except Exception: pass
    open(p, "w").write("".join(g + "\n" for g in good)); print(p, len(good))
