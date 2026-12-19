#!/usr/bin/env python3
"""Round 10 overnight queue (runs on spark, needs no laptop). Detached: setsid nohup nice -n 10 python3 scripts/queue_overnight.py >> logs/queue_overnight.log 2>&1 &
Deadline 2026-12-16 11:00 PKT. Never touches other users' processes. A failing stage is logged and skipped. Resume = just start it again (state in queue_state.json)."""
import os, re, sys, json, time, glob, signal, shutil, subprocess, datetime as dt
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"; os.chdir(S)
DEADLINE = dt.datetime(2027, 1, 31, 11, 0, tzinfo=dt.timezone(dt.timedelta(hours=5))).timestamp()
T0 = time.time(); STATE = "queue_state.json"
import fcntl
if "--dry" not in sys.argv:  # 12-18: one queue process only (two would race on BEST_SPEAKER.txt / the state file); the lock dies with the process, so the cron watchdog restart is never blocked
    _LK = open("queue.lock", "w")
    try: fcntl.flock(_LK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: print("another queue_overnight.py holds queue.lock, exiting"); sys.exit(0)
try: st = json.load(open(STATE))
except Exception: st = {"built": False, "pre": False, "stage": 0, "failed": [], "stopped_by_dog": []}  # missing/corrupt state (reboot) = start from nothing; runs resume from checkpoints
st.setdefault("pre", False)
def log(*a): print(dt.datetime.now().strftime("%m-%d %H:%M:%S"), *a, flush=True)
def save(): json.dump(st, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)
def sh(c, t=600):
    try: return subprocess.run(["bash", "-c", c], capture_output=True, text=True, timeout=t).stdout
    except Exception as e: log("sh fail", c[:60], e); return ""
def mem(): return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6
def ours(cmd): return "r10" in cmd or "/kamal/" in cmd or "sound-garden" in cmd
def foreign_gb():
    t = 0.0
    for l in sh("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits").splitlines():
        try:
            pid, m = [x.strip() for x in l.split(",")]; cmd = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
            if not ours(cmd): t += float(m) / 1024
        except Exception: pass
    return t
def running():
    d = {}
    for l in sh("ps -eo pid,cmd").splitlines():
        m = re.search(r"^\s*(\d+) python3 -m piper_tts.train fit .*--data.voice_name en_GB-r10(\w+) ", l)
        if m: d.setdefault(m.group(2), []).append(int(m.group(1)))
    return {k: min(v) for k, v in d.items()}
def ckpts(run): return sorted(glob.glob(f"runs/{run}/ckpts/step*.ckpt"), key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
def last_step(run): c = ckpts(run); return int(re.search(r"step(\d+)", c[-1]).group(1)) if c else 0
def scores():
    sc = {}
    for f in glob.glob("logs/snap_*.tsv"):
        for l in open(f):
            t = l.split("\t")
            if len(t) < 4 or "s12" in t[1]: continue
            m = re.search(r"recal 0.380 \(provisional\): all (\d+)/47", t[3]); o = re.search(r"old 0.698: all (\d+)/47", t[3]); v = re.search(r"mean_ver=([\d.]+)", t[3])
            if m and o and v: sc.setdefault(t[1], []).append((int(m.group(1)), int(o.group(1)), float(v.group(1))))
    out = {}
    for k, v in sc.items():
        mm = re.match(r"([A-Z]\w*?)(\d+)$", k)
        if not mm or len(v) < 2: continue
        run, step = mm.group(1), int(mm.group(2)); p = f"runs/{run}/ckpts/step{step}.ckpt"
        if os.path.exists(p): out[p] = (sum(x[0] for x in v) / len(v) + 0.1 * sum(x[1] for x in v) / len(v) + 5 * sum(x[2] for x in v) / len(v), k)
    return out
def best(n=1, exclude=()):
    s = sorted(((v[0], p, v[1]) for p, v in scores().items() if p not in exclude), reverse=True); return s[:n]
def launch(run, csv, base, steps, lr, extra=""):
    ck = ckpts(run)
    if ck: b, ex = "NONE", f"--ckpt_path {S}/{ck[-1]}"
    else: b, ex = base, ""
    cmd = f"setsid nohup nice -n 10 bash scripts/train10.sh {run} {S}/data/mix/{csv} {b} {steps} 32 {lr} {lr} --data.num_workers 8 {extra} {ex} >> logs/train_{run}.log 2>&1 < /dev/null &"
    log("LAUNCH", run, csv, "base", base if not ck else "resume " + ck[-1], steps, lr, extra); sh(cmd)
    if not sh(f"ps -eo cmd | grep 'snap10.sh {run} ' | grep -v grep"): sh(f"setsid nohup bash scripts/snap10.sh {run} {steps} > logs/snap_watch_{run}.log 2>&1 < /dev/null &")
def kill_run(run, pid): log("STOP", run, "pid", pid, "step", last_step(run)); os.kill(pid, signal.SIGTERM)
# ---- plan: name -> (csv, steps, lr, extra); K main chain + variants
BASES = {"X": f"{S}/runs/R/ckpts/step5000.ckpt", "X2": f"{S}/runs/R/ckpts/step5000.ckpt", "Y": f"{S}/runs/X2/ckpts/step8000.ckpt", "Y3": f"{S}/runs/Y/ckpts/step1000.ckpt", "W": f"{S}/runs/R/ckpts/step5000.ckpt", "S": f"{S}/runs/S/base_K8000_sym.ckpt", "S2": f"{S}/runs/S/base_K8000_sym.ckpt", "T": f"{S}/runs/S2/ckpts/step3000.ckpt", "U": f"{S}/runs/R/ckpts/step3000.ckpt", "V1": f"{S}/runs/R/ckpts/step5000.ckpt", "V2": f"{S}/runs/R/ckpts/step5000.ckpt", "V3": f"{S}/runs/R/ckpts/step5000.ckpt"}
VARS = {"X": ("metadata_X.csv", 8000, "5e-5", ""), "X2": ("metadata_X2.csv", 30000, "5e-5", ""), "Y": ("metadata_Y.csv", 60000, "2e-5", ""), "Y3": ("metadata_Y3.csv", 60000, "1e-5", ""),  # Y3 DRAFT (not in want): start only if Y_4000 3-draw is still worse than Y_1000; stop Y first
     "W": ("metadata_W.csv", 8000, "5e-5", ""), "V1": ("metadata_V1.csv", 0, "5e-5", ""), "V2": ("metadata_V2.csv", 2000, "5e-5", ""), "V3": ("metadata_V3.csv", 2000, "5e-5", ""), "U": ("metadata_K_fric.csv", 6000, "1e-4", ""), "T": ("metadata_T.csv", 4500, "2e-4", ""), "S": ("metadata_S.csv", 8000, "5e-5", ""), "S2": ("metadata_S2.csv", 3500, "5e-5", ""), "R": ("metadata_K_fric.csv", 8000, "5e-5", ""), "P": ("metadata_K_nocuts.csv", 8000, "1e-4", ""), "Q": ("metadata_K_nocuts.csv", 8000, "5e-5", "--model.use_mrd true"), "L": ("metadata_K.csv", 8000, "5e-5", "--model.use_mrd true"), "M": ("metadata_K_nocuts.csv", 0, "5e-5", ""), "N": ("metadata_K.csv", 8000, "1e-4", "")}
CHAIN = [("K", 12000, "5e-5")]  # KB..KD dropped: K is on a plateau on the ruler, lowering lr only polishes
def build():
    cf = f"{R}/round2/vctk_cuts/metadata_cuts_approved.csv"
    log("BUILD K, cuts file", os.path.exists(cf)); sh(f"cd {R} && nice -n 10 .venv-a/bin/python round2/speaker_r10/scripts/build_K10.py", 1700)
    if os.path.exists(f"data/mix/metadata_K.csv"):
        rows = [l for l in open("data/mix/metadata_K.csv") if not l.startswith("cut_")]; open("data/mix/metadata_K_nocuts.csv", "w").writelines(rows); st["pre"] = True; st["built"] = os.path.exists(cf); save(); log("built K rows", len(open("data/mix/metadata_K.csv").readlines()))
    else: st["failed"].append("build K"); log("BUILD FAILED"); st["pre"] = True; st["built"] = True; save()
def split_tag(tag):
    for k in range(1, len(tag)):
        if tag[:k][0].isalpha() and tag[k:].isdigit() and os.path.exists(f"exports/{tag[:k]}_{tag[k:]}.onnx"): return tag[:k], tag[k:]
    return re.match(r"([A-Z]\w*?)(\d+)$", tag).groups()
def ruler_top(n):  # rank by the 564-clip ruler (mean v6) when it exists; ties/missing fall back to best()
    out = []
    try:
        for l in open("logs/ruler.txt"):
            m = re.match(r"(\w+): mean_v6 ([\d.]+)", l)
            if m and not m.group(1).endswith(("a", "b")): out.append((float(m.group(2)), "", m.group(1)))
    except Exception: pass
    seen = {}
    for sc, p, t in out: seen[t] = (sc, p, t)
    return sorted(seen.values(), reverse=True)[:n]
def done(run, steps): return last_step(run) >= steps
def finalize():
    log("DEADLINE reached: finalize")
    for r, p in running().items(): kill_run(r, p)
    for r in ("snap10.sh",): sh("ps -eo pid,cmd | grep 'snap10.sh' | grep -v grep | awk '{print $1}' | xargs -r kill")
    top = ruler_top(3) or best(3); os.makedirs("res/final_page_wavs", exist_ok=True); os.makedirs("hf_ready", exist_ok=True); lines = []
    for sc, p, tag in top:
        run, step = split_tag(tag); onx = f"exports/{run}_{step}.onnx"
        if not os.path.exists(onx): continue
        sh(f"source {R}/.venv-piper/bin/activate; SETTINGS=res/sweepG3000/best_settings_vctk_p225.json python scripts/eval10.py {onx} res/final_page_wavs/{tag} vctk_p225 > /dev/null 2>&1", 900)
        lines.append(f"| {tag} | {sc:.2f} | {p} |")
    if top:
        run, step = split_tag(top[0][2]); onx = f"exports/{run}_{step}.onnx"
        out = sh(f"source {R}/.venv-piper/bin/activate; python scripts/fold_sid10.py {onx} vctk_p225 hf_ready/{run}{step}_p225 2>&1 | tail -2", 1200)
        for f in (onx, onx + ".json"): shutil.copy(f, "hf_ready/")
        card = f"""# Speaker round 10 ({run} step {step}), INTERNAL tier
Date: 2026-12-16. Piper-medium VITS, 22.05 kHz, multi-speaker (VCTK 0.92 CC BY 4.0 + isolated sounds), warm start alba medium (MIT checkpoint, CC BY data). Flags: 250 alone, 249 cut, 251 word.
**INTERNAL only**: trained with research-tier YouTube clips, River-derived / voice-converted takes, the iso_alice voice (ElevenLabs-modelled) and teacher-derived clips. Not for public release until Kamal decides.
Files: {run}_{step}.onnx (fp32 multi-speaker + .json speaker table), *_fold.onnx (speaker baked) and *_fold_int8.onnx (baked + int8). Sizes/RTF line from the export: {out.strip()}
Scores: machine only (v6 verifier recal 0.380 count of 47 etc.), see OVERNIGHT_STATUS.md. Nobody has listened. Inference: stops 0.12 s, noise_w 0, per-sound settings in res/sweepG3000/best_settings_vctk_p225.json.
"""
        if run[0] in "ST" and os.path.exists("data/mix/S_symbols.json"): shutil.copy("data/mix/S_symbols.json", "hf_ready/isolated_symbols.json"); card += "NOTE: this model uses a dedicated symbol id per isolated sound (isolated_symbols.json: sound -> id); input is [1, 0, ID, 0, 2], no alone flag.\n"
        open("hf_ready/MODEL_CARD.md", "w").write(card); open("hf_ready/sizes.txt", "w").write(sh("ls -l hf_ready"))
    try:  # best single-voice baked table (chosen tag in logs/best_bake.txt)
        tag = open("logs/best_bake.txt").read().split()[0]; sv = "hf_ready/single_voice"; os.makedirs(sv, exist_ok=True)
        for f in glob.glob(f"res/bake/{tag}/best/*.wav") + [f"res/bake/{tag}/best.json", f"res/bake/{tag}/best/check2.json", f"res/critic_bake_{tag}.tsv", "logs/best_bake.txt"]:
            if os.path.exists(f): shutil.copy(f, sv)
    except Exception as e: log("single voice copy failed", e)
    rs = {r: last_step(r) for r in ["A", "B", "C", "G", "H", "J", "K", "KB", "KC", "KD", "L", "M", "N"] if os.path.isdir(f"runs/{r}")}
    open("OVERNIGHT_STATUS.md", "w").write("# Overnight status (queue)\nRuns and last checkpoint step: %s\nFailed stages: %s\nTop checkpoints by machine score:\n| tag | score | ckpt |\n|---|---|---|\n%s\n\nPer-snapshot table: `bash /tmp/summ_r10.sh`-style summary of logs/snap_*.tsv. Final wavs: res/final_page_wavs/. HF folder: hf_ready/ (push from the laptop; token never on spark).\n" % (rs, st["failed"], "\n".join(lines)))
    log("FINAL done"); sys.exit(0)

# ---- 12-17 overnight auto-gate / auto-switch / auto-bake (speaker_auto.py holds the pure rules). Demo 12-18 11:00 PKT: no new run starts after 08:30; no new bake starts after 08:00 (a bake takes ~1 h; last bake must end by 09:15).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import speaker_auto as SA
PKT = dt.timezone(dt.timedelta(hours=5)); STOP_NEW = float("inf"); BAKE_LAST = float("inf")  # 12-18 10:40: Kamal removed the 08:30 freeze: run until he says stop, GPU never idle
DRY = "--dry" in sys.argv
st.setdefault("cur", "Y"); st.setdefault("used", ["Y"]); st.setdefault("var", {}); st.setdefault("best", None); st.setdefault("bakefail", {})
E250 = "--trainer.callbacks.every_n_train_steps=250"
PRESET = ("Y8", "Y9", "Y10", "Y11")  # 12-18 12:40: variants with their own base/steps/extra; never overridden by st["var"] or the switch (the old override dropped the 250-step checkpoint flag)
for _n, (_c, _l, _b) in st["var"].items():
    if _n not in PRESET: VARS[_n] = (_c, 60000, _l, "--trainer.callbacks.every_n_train_steps=250"); BASES[_n] = f"{S}/{_b}"
VARS["Y3"] = ("metadata_Y3.csv", 60000, "1e-5", ""); VARS["Y4"] = ("metadata_Y3.csv", 60000, "5e-6", ""); VARS["Y5"] = ("metadata_Y5.csv", 60000, "1e-5", "")
# 12-18 round 2: Y6 = sentences cut to 25% (lr 1e-5 from Y_1000); Y7 = Y_1000 on metadata_Y3 lr 1e-5, ckpt+export every 250, ends at 1500
VARS["Y6"] = ("metadata_Y6.csv", 60000, "1e-5", ""); BASES["Y6"] = f"{S}/runs/Y/ckpts/step1000.ckpt"
VARS["Y7"] = ("metadata_Y3.csv", 1500, "1e-5", "--trainer.callbacks.every_n_train_steps=250"); BASES["Y7"] = f"{S}/runs/Y/ckpts/step1000.ckpt"
# 12-18 round 3: Y8 = Y6 step500 on metadata_Y8 (10% sentences) lr 5e-6; Y9 = Y_1000 on metadata_Y6 (25%) lr 1e-5. Both: ckpt+export every 250, end at 1500
VARS["Y8"] = ("metadata_Y8.csv", 1500, "5e-6", "--trainer.callbacks.every_n_train_steps=250"); BASES["Y8"] = f"{S}/runs/Y6/ckpts/step500.ckpt"
VARS["Y9"] = ("metadata_Y6.csv", 1500, "1e-5", "--trainer.callbacks.every_n_train_steps=250"); BASES["Y9"] = f"{S}/runs/Y/ckpts/step1000.ckpt"
# 12-18 round 4, LANE B (second concurrent run, Kamal: use spare box capacity). Own chain, preset base/steps/extra, ckpt+export every 250, ends at 1500.
#  Y10 = metadata_Y6 (25% sentences) warm-started from X2_8000 (a different base from every Y run) at lr 5e-6.
#  Y11 = metadata_Y11 (25% sentences + 3 copies of the phone-checked alone clips = Y6 rows + Y3's d1_/d2_ copies) from Y_1000, lr 1e-5: alone-clip share up with fewer sentences, not the all-sentence mix that Y3/Y7 showed is worse.
VARS["Y10"] = ("metadata_Y6.csv", 1500, "5e-6", E250); BASES["Y10"] = f"{S}/runs/X2/ckpts/step8000.ckpt"
VARS["Y11"] = ("metadata_Y11.csv", 1500, "1e-5", E250); BASES["Y11"] = f"{S}/runs/Y/ckpts/step1000.ckpt"
B_CHAIN = SA.B_CHAIN; st.setdefault("curB", None); st.setdefault("usedB", [])
st.setdefault("gen", {}); st.setdefault("retire", [])
STOPFILE = f"{R}/STOP_NEW"   # Kamal's stop switch: `touch ~/kamal/phonics-model/STOP_NEW` = no NEW run starts (running ones finish: generated runs end at 2000 steps); `rm` it to continue
def stop_new(): return time.time() >= STOP_NEW or os.path.exists(STOPFILE)
def gen_register(c):   # make a generated cfg known to VARS / BASES / lane lists (also called at startup for the history)
    VARS[c["name"]] = (c["csv"], c["steps"], c["lr"], f"{E250} --seed_everything {c['seed']}"); BASES[c["name"]] = f"{S}/{c['base']}"
    if c["lane"] == "B" and c["name"] not in B_CHAIN: B_CHAIN.append(c["name"])
for _c in st["gen"].values(): gen_register(_c)
def new_gen(lane, bc):
    """Append a new generated variant for `lane` (history in st["gen"] + logs/gen_variants.tsv). bc = best ckpt path."""
    c = SA.gen_variant(st["gen"], bc, lane)   # 12-19: rotation Ys (strict-clean) -> Yw (weak-sound focus) -> Yf (fresh base), see speaker_auto.FAMILY
    if not os.path.exists(f"data/mix/{c['csv']}"): log("GEN: data", c["csv"], "missing for", c["family"], "-> falling back to the plain Yg variant"); c = SA.gen_variant(st["gen"], bc, lane, family="g")
    st["gen"][c["name"]] = c; gen_register(c); st["used" if lane == "A" else "usedB"].append(c["name"]); save()
    open("logs/gen_variants.tsv", "a").write("\t".join(str(x) for x in (dt.datetime.now().strftime("%m-%d %H:%M"), lane, c["name"], c["base"], c["csv"], c["lr"], c["seed"], c["steps"], c.get("family", "Yg"))) + "\n"); return c
B_PEAK_GB = 14.0   # measured: Y9r1 start dropped MemAvailable by 14 GB in its first tick (steady state ~5-8 GB); the margin a new speaker run must leave
B_MAX_FG = 8.0     # start lane B only when other users GPU memory is <= 8 GB (same threshold the old allowed-runs rule used for 2 runs)
def best_ckpt(tag):
    r, n = tag.rsplit("_", 1); p = f"runs/{r}/ckpts/step{n}.ckpt"; return p if os.path.exists(p) else None
def bake_busy(): return bool(sh("ps -eo cmd | grep -E '[b]ake_best.sh|[b]akeY1000.sh|[b]akeX2.sh|[b]ake10.py|[p]honrec10.py res/bake'").strip())
def bake_tick(best):
    if not best: return
    T = f"{best}fix_p228"; D = f"res/bake/{T}"; busy = bake_busy()
    if os.path.exists(f"{D}/best_clean.json") and not busy:
        cur = os.path.realpath("res/bake/BEST") if os.path.exists("res/bake/BEST") else ""
        if cur != os.path.realpath(D):
            log("BAKE OK ->", "res/bake/BEST =", T, "(dry)" if DRY else "")
            if not DRY: os.symlink(T, "res/bake/BEST.tmp") if not os.path.lexists("res/bake/BEST.tmp") else None; os.replace("res/bake/BEST.tmp", "res/bake/BEST")
    elif not busy and os.path.exists(f"exports/{best}.onnx") and st["bakefail"].get(T, 0) < 2 and time.time() < BAKE_LAST:
        log("BAKE START", best, "(dry)" if DRY else "")
        if not DRY: st["bakefail"][T] = st["bakefail"].get(T, 0) + 1; save(); sh(f"setsid nohup nice -n 10 bash scripts/bake_best.sh {best} > logs/bake_{best}.log 2>&1 < /dev/null &")
def auto_tick(run):
    """-> want list. Gate: best export by the 3-draw vowtest (ruler floor). Switch: current run's last 2 x3 results both worse than best -> stop it, start next variant from the best checkpoint."""
    x3d, rul = SA.x3(), SA.rulers(); best = SA.pick_best(x3d, rul); cur = st["cur"]
    if best and best != st["best"]:
        log("BEST_SPEAKER", best, x3d[best], "ruler", SA.ruler_of(best, rul), "(dry)" if DRY else "")
        if not DRY: st["best"] = best; open("res/BEST_SPEAKER.txt.tmp", "w").write(best + "\n"); os.replace("res/BEST_SPEAKER.txt.tmp", "res/BEST_SPEAKER.txt"); save()
    bake_tick(best)
    stopped = stop_new()
    if not stopped and best:
        sw = SA.should_switch(x3d, best, cur) or (cur not in run and done(cur, VARS.get(cur, ("", 60000))[1])) or cur in st["retire"]
        if sw:
            bc = best_ckpt(best)
            if not bc: log("switch blocked: best ckpt missing", best)
            else:
                nxt = [n for n, _, _ in SA.CHAIN if n not in st["used"]]
                if nxt or DRY: name, csv, lr = SA.next_variant(st["used"], best, VARS) if nxt else ("Yg%d" % (1 + len(st["gen"])), SA.GEN_CSV, "gen")
                else: g = new_gen("A", bc); name, csv, lr = g["name"], g["csv"], g["lr"]; st["used"].pop()   # new_gen already appended the name to used; the SWITCH code below appends it once
                log("SWITCH", cur, "->", name, csv, lr, "from", bc, "best", best, x3d[best], "last2", [(t, x3d[t]) for _, t in SA.run_results(x3d, cur)[-2:]], "(dry)" if DRY else "")
                if not DRY:
                    st["used"].append(name); st["cur"] = name
                    if name not in PRESET and name not in st["gen"]: st["var"][name] = [csv, lr, bc]; VARS[name] = (csv, 60000, lr, "--trainer.callbacks.every_n_train_steps=250"); BASES[name] = f"{S}/{bc}"
                    save()
                    if cur in run: kill_run(cur, run[cur])
                    cur = name
    if not stopped and not DRY:
        for r in list(run):   # an old run that survived its SIGTERM
            if r != cur: log("old run still alive, stopping again", r); kill_run(r, run[r])
    return [] if stopped else [cur]


def claim_start(cool=420):
    """Shared by the speaker queue and the listener queue: only ONE lane-B job may start per `cool` seconds, so two queues can never both start on the same free-memory reading (a new job spikes memory in its first minutes)."""
    import fcntl
    with open(os.path.expanduser("~/kamal/phonics-model/round2/laneb_start.lock"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if time.time() - os.fstat(f.fileno()).st_mtime < cool: return False
        os.utime(f.fileno(), None); return True

def lane_b_tick(run, m, m_eff, fg):
    """Lane B = second concurrent speaker run. Returns the new MemAvailable estimate. Pure rules in speaker_auto (b_next, b_can_start, b_must_stop)."""
    runB = SA.lane_b_runs(run, B_CHAIN)
    if st["curB"] and st["curB"] not in runB and done(st["curB"], VARS[st["curB"]][1]): log("LANE B done", st["curB"]); st["curB"] = None; save()
    if SA.b_must_stop(m_eff) and runB:
        r, p = sorted(runB.items(), key=lambda kv: -kv[1])[0]; log("LANE B yield: memory", round(m_eff), "GB < 40, stopping", r, "by pid (resumes from its checkpoint later)"); kill_run(r, p); runB.pop(r); return m
    if runB and st["curB"] in runB and st["curB"] in st["gen"] and st.get("best") and SA.should_switch(SA.x3(), st["best"], st["curB"]):
        r = st["curB"]; log("LANE B generated run", r, "had 4 worse gates, stopping by pid"); kill_run(r, runB[r]); st["curB"] = None; save(); return m
    if runB: return m
    if stop_new(): return m
    if not st["curB"]:
        nb = SA.b_next(st["usedB"], B_CHAIN)
        if not nb:
            bc = best_ckpt(st["best"]) if st.get("best") else None
            if not bc: log("lane B: nothing to generate, best ckpt missing"); return m
            nb = new_gen("B", bc)["name"]; st["usedB"].pop(); log("LANE B GEN", nb, st["gen"][nb])
        if not nb: return m
        st["curB"] = nb; st["usedB"].append(nb); save(); log("LANE B next", nb)
    w = st["curB"]
    if time.time() - LAST[0] < 360: return m
    if not SA.b_can_start(m, fg, B_PEAK_GB, B_MAX_FG): log("lane B waits: avail %.0f GB (needs %.0f + 40), foreign GPU %.1f GB (max %.0f)" % (m, B_PEAK_GB, fg, B_MAX_FG)); return m
    csv, steps, lr, extra = VARS[w]
    if not os.path.exists(f"data/mix/{csv}"): log("lane B: missing", csv); return m
    if not claim_start(): log("lane B waits: another lane-B job started < 7 min ago"); return m
    try: launch(w, csv, BASES[w], steps, lr, extra); LAST[0] = time.time(); return m - B_PEAK_GB
    except Exception as e: st["failed"].append(w); st["curB"] = None; save(); log("lane B launch fail", w, e); return m

def thin():
    """Weekend disk control (every 30 min). Finished runs only (not running, not cur/curB): delete the per-run dataset cache (5 GB, rebuilt only if a run is resumed) and every ckpt whose export is done (exports/RUN_N.done) EXCEPT
    steps that are multiples of 1000, the global best, every tag that was ever BEST_SPEAKER, the 4 best by the machine score, and every ckpt used as a base by any variant. Exports, res/ and logs are never touched. Manifest: logs/thin_manifest.tsv."""
    try:
        live = set(running()) | {st["cur"], st.get("curB")}
        keep = {os.path.realpath(p) for p in BASES.values()} | {os.path.realpath(f"{S}/{v[2]}") for v in st["var"].values() if len(v) > 2} | {os.path.realpath(f"{S}/{c['base']}") for c in st["gen"].values()}
        for t in [st.get("best")] + re.findall(r"BEST_SPEAKER (\w+)", open("logs/queue_overnight.log", errors="replace").read()):
            p = best_ckpt(t) if t else None
            if p: keep.add(os.path.realpath(p))
        keep |= {os.path.realpath(p) for _, p, _ in best(4)}
        freed = 0
        for r in glob.glob("runs/*"):
            run = os.path.basename(r)
            if run in live or not os.path.isdir(f"{r}/ckpts"): continue
            cs = ckpts(run)
            if not cs or time.time() - os.path.getmtime(cs[-1]) < 3600: continue   # still fresh (a watcher may be exporting)
            if all(os.path.exists(f"exports/{run}_{int(re.search(r'step(\d+)', c).group(1))}.done") for c in cs):   # every export done: its snap10.sh watcher only sleeps (they leaked 50+ of them); stop it BY PID
                for l in sh("ps -eo pid,cmd").splitlines():
                    m_ = re.match(r"\s*(\d+) bash scripts/snap10\.sh (\S+) ", l)
                    if m_ and m_.group(2) == run: os.kill(int(m_.group(1)), signal.SIGTERM); open("logs/thin_manifest.tsv", "a").write(f"{dt.datetime.now():%m-%d %H:%M}\twatcher {run} pid {m_.group(1)}\n")
            if os.path.isdir(f"{r}/cache"): freed += int(sh(f"du -sm {r}/cache | cut -f1") or 0); shutil.rmtree(f"{r}/cache", ignore_errors=True); open("logs/thin_manifest.tsv", "a").write(f"{dt.datetime.now():%m-%d %H:%M}\t{r}/cache\n")
            for c in cs:
                n = int(re.search(r"step(\d+)", c).group(1))
                if n % 1000 == 0 or os.path.realpath(c) in keep or not os.path.exists(f"exports/{run}_{n}.done"): continue
                freed += os.path.getsize(c) // 2 ** 20; os.remove(c); open("logs/thin_manifest.tsv", "a").write(f"{dt.datetime.now():%m-%d %H:%M}\t{c}\n")
        if freed: log("thin freed MB", freed)
    except Exception as e: log("thin error", repr(e))

if DRY:
    log("DRY RUN (no side effects): cur", st["cur"], "running", running()); print("want", auto_tick(SA.lane_a_runs(running(), B_CHAIN)))
    _bc = best_ckpt(st["best"]) if st.get("best") else None; _g = dict(st["gen"])
    for _lane in ("A", "B", "A", "B", "A"): _c = SA.gen_variant(_g, _bc, _lane); _g[_c["name"]] = _c; print("would append next, lane", _lane, "->", _c)
    sys.exit(0)
PREV = [99.0]; LAST = [0.0]; LAST_THIN = [0.0]
log("QUEUE START pid", os.getpid(), "deadline", DEADLINE)
while True:
    try:
        if time.time() >= DEADLINE: finalize()
        if not st["pre"] or (not st["built"] and os.path.exists(f"{R}/round2/vctk_cuts/metadata_cuts_approved.csv")): build()  # no-cuts data at once; rebuild with cuts when the csv lands
        m, fg = mem(), foreign_gb(); runAll = running(); run = SA.lane_a_runs(runAll, B_CHAIN); m_eff = max(m, PREV[0]); PREV[0] = m  # one low reading (a run starting up) does not kill anything
        allowed = 1 if (fg > 8 or m_eff < 40) else 2 if (fg > 1.5 or m_eff < 44) else 3 if m_eff < 50 else 4
        # J: let it continue to 3000 (flat by rule afterwards) then stop
        if "J" in run and last_step("J") >= 3000 and os.path.exists("exports/J_3000.done"): kill_run("J", run["J"]); run.pop("J")
        # build priority list
        want = []
        if "J" in run: want.append("J")
        if os.path.exists("data/mix/metadata_T.csv") and not done("T", 4500) and "T" not in st["failed"]: want.append("T")
        if os.path.exists(BASES["S"]) and not done("S", 3000) and "S" not in st["failed"]: want.append("S")  # dedicated isolated-sound symbols: top priority
        for v in ("V1", "V2", "V3"):
            if os.path.exists(f"data/mix/metadata_{v}.csv") and not done(v, VARS[v][1]) and v not in st["failed"]: want.insert(0, v)  # single-voice specialisation
        if not done("U", 6000) and "U" not in st["failed"]: want.append("U")  # decoder-only fine-tune (human clips through the decoder score 0.65 vs 0.82 for the clips themselves)
        if not done("R", 5000) and "R" not in st["failed"]: want.append("R")  # best per step on the multi-speaker ruler
        if os.path.exists("data/mix/metadata_X.csv") and not done("X", 8000) and "X" not in st["failed"]: want.insert(0, "X")  # W + vowel-cut iso/aug for m/n/sh/l/y (cleanvow10)
        if os.path.exists("data/mix/metadata_X2.csv") and not done("X2", 30000) and "X2" not in st["failed"]: want.insert(0, "X2")  # X minus held/harv clips that carry a vowel (m/n/l/y); was W + vowel-cut iso/aug for m/n/sh/l/y (cleanvow10)
        if os.path.exists("data/mix/metadata_W.csv") and not done("W", 8000) and "W" not in st["failed"]: want.insert(0, "W")  # held-sound clips (hold10.py, checker-passed): fix the added vowel on m/n/sh
        if os.path.exists("data/mix/metadata_S2.csv") and not done("S2", 3500) and "S2" not in st["failed"]: want.append("S2")
        if st["pre"] and not st["built"]:
            want += [v for v in ("M", "P", "Q") if not done(v, VARS[v][1]) and v not in st["failed"]]
        if st["built"]:
            main = None
            for i, (n, steps, lr) in enumerate(CHAIN):
                if not done(n, steps) and n not in st["failed"]: main = (n, steps, lr); break
            if main: want.append(main[0])
            for v in ("R", "L", "M", "P", "Q"):
                if not done(v, VARS[v][1]) and v not in st["failed"]: want.append(v)
        want = auto_tick(run); allowed = min(allowed, 1)  # one run of ours at a time; mem guard below (m - 12 < 40) kept
        active = [w for w in want if w in run]
        while len(run) > allowed:   # yield: newest (last in priority) first
            order = [w for w in want if w in run] + [r for r in run if r not in want]
            r = order[-1]; kill_run(r, run[r]); run.pop(r)
        nrun = len(run)
        for w in want:
            if nrun >= allowed or w in run or time.time() - LAST[0] < 360: continue  # stagger launches: startup spikes memory
            if m - 12 < 40: break
            if w in VARS: csv, steps, lr, extra = VARS[w]
            else: csv, steps, lr = "metadata_K.csv", main[1], main[2]; extra = ""
            b = best()
            base = f"{S}/{b[0][1]}" if b else f"{S}/runs/G/ckpts/step3000.ckpt"
            if w in BASES: base = BASES[w]
            if w in VARS and "K" in [x for x in want]: pass
            try: launch(w, csv, base, steps, lr, extra); nrun += 1; m -= 12; LAST[0] = time.time()
            except Exception as e: st["failed"].append(w); save(); log("launch fail", w, e)
        # crashed run detection: wanted, not running, was launched > 20 min ago without new ckpt -> skip after 3 relaunches
        # watchers for running runs
        for r in running():
            if not sh(f"ps -eo cmd | grep 'snap10.sh {r} ' | grep -v grep"): sh(f"setsid nohup bash scripts/snap10.sh {r} 12000 > logs/snap_watch_{r}.log 2>&1 < /dev/null &")
        # disk
        if int(sh("df --output=avail -BG . | tail -1").strip().rstrip("G") or 999) < 150:
            keep = {p for _, p, _ in best(4)} | {p for p in (best_ckpt(st["best"]),) if p} if st.get("best") else {p for _, p, _ in best(4)}
            for r in glob.glob("runs/*"):
                if os.path.basename(r) in running(): continue
                for c in ckpts(os.path.basename(r)):
                    if c not in keep and int(re.search(r"step(\d+)", c).group(1)) % 2000: os.remove(c); log("pruned", c)
        if time.time() - LAST_THIN[0] > 1800: LAST_THIN[0] = time.time(); thin()
        m = lane_b_tick(runAll, m, m_eff, fg)
        log("tick mem %.0f foreign %.1f allowed %d running %s steps %s laneB %s" % (m, fg, allowed, sorted(running()), {r: last_step(r) for r in running()}, st["curB"]))
    except SystemExit: raise
    except Exception as e: log("tick error", repr(e))
    time.sleep(120)
