import csv,sys,os,io
p=os.path.expanduser("~/kamal/phonics-model/webharvest/sources.csv")
rows=list(csv.reader(open(p)))
if "round" not in rows[0]:
    rows[0].append("round"); rows=[rows[0]]+[r+["1"] for r in rows[1:]]
# args: label url what licence accent speaker tier status why
new=sys.argv[1:]+[""]*(9-len(sys.argv[1:]))
rows.append(new[:9]+["2"])
csv.writer(open(p,"w",newline="")).writerows(rows)
print("rows",len(rows)-1)
