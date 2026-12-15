import re, sys
txt = open(sys.argv[1]).read(); out = ["| stage | size | T1c clean | T1c phone-sim | Chaski LOSO | NNCES child | top-1 T1c | AC10 (v6 protocol) | ear correct / close / wrong accepted |", "|---|---|---|---|---|---|---|---|---|"]
for blk in re.split(r"\n## ", "\n" + txt)[1:]:
    st = blk.split()[0]
    for sz, body in re.findall(r"### (\w+)\n```\n(.*?)```", blk, re.S):
        m = re.search(r"M3 \| T1c clean acc (\d+) wa (\d+) \| T1c phone-sim acc (\d+) wa (\d+) \| Chaski LOSO acc (\d+) wa (\d+) \| NN acc (\d+) wa (\d+)", body); t = re.search(r"'T1c_clean': ([\d.]+)", body); pc = re.search(r"AC10 (\d+)", body)
        e = re.search(r"'correct': \{'n': 27, 'accept': ([\d.]+).*?'close': \{'n': 126, 'accept': ([\d.]+).*?'wrong': \{'n': 35, 'accept': ([\d.]+)", body, re.S)
        if m: out.append(f"| {st} | {sz} | {m[1]} / {m[2]} | {m[3]} / {m[4]} | {m[5]} / {m[6]} | {m[7]} / {m[8]} | {float(t[1])*100:.0f} | {pc[1] if pc else '-'} | " + (" / ".join(f"{float(x)*100:.0f}" for x in e.groups()) if e else "-") + " |")
print("\n".join(out))
