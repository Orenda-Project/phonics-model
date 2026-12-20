import json,sys,collections
o=json.load(open(sys.argv[1]))['sounds']; k=json.load(open(sys.argv[2])); res={}
for sid,v in o.items():
    ov=v['overall']; m={'X':k[sid]['X'],'Y':k[sid]['Y'],'tie':'tie'}; r=m[ov]
    cw=[m[c] if c in m else c for c in v['clearly_worse']] if v['clearly_worse'] else []
    res[sid]=(r,cw)
print(collections.Counter(r for r,_ in res.values()))
print('NEW worse/tie:',{s:r for s,(r,c) in res.items() if r!='new'}); print('clearly worse:',{s:c for s,(r,c) in res.items() if c})
json.dump(res,open(sys.argv[3],'w'))
