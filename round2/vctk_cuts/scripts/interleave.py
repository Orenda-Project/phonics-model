import json,collections,sys
by=collections.OrderedDict()
for l in open(sys.argv[1]): by.setdefault(json.loads(l)["speaker"],[]).append(l)
q=list(by.values()); out=[]; i=0
while i<max(map(len,q)):
    for L in q:
        if i<len(L): out.append(L[i])
    i+=1
open(sys.argv[2],"w").write("".join(out)); print(len(out),len(by))
