"""smoke test of listener family commands (spark). usage: smoke_l.py se|td|tf  -> prints the command and runs it with tiny steps; names smoke_*"""
import sys, json, subprocess, os
sys.path.insert(0, "scripts"); import queue10, gen10
kind = sys.argv[1]; st = json.load(open("stages10.json"))
if kind == "se": c = gen10.mk_se(st); c.update(name="smoke_se", steps=20)
elif kind == "tf": c = gen10.mk_tf(st); c.update(name="smoke_tf", steps=12, args=c["args"] + ["--ckpt-every", "6", "--verify-args", "--epochs 1 --reps 4 --seeds 1 --muh 400"])
elif kind == "td":
    T = dict(name="smoke_tf", steps=12); c = gen10.mk_td(st, T); c.update(name="smoke_td", steps=20)
cmd, env = queue10.build_cmd(c, 0)
if kind in ("se", "td"): cmd += ["--ckpt-every", "10", "--workers", "3"]
if kind == "tf": cmd += ["--workers", "3", "--bs", "8"]
print(" ".join(cmd)); sys.stdout.flush()
sys.exit(subprocess.call(cmd, env=env, cwd=queue10.V7))
