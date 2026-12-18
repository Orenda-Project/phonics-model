#!/usr/bin/env python3
"""Laptop-side sync: pull new BEST speaker / listener from spark, upload to the public HF repo oyekamal/phonics-models (never changes visibility).

Spark never pushes to HF and holds no token. Run from cron (see RUNLOG 2026-12-18).
State: ~/.cache/phonics-hf-sync/uploaded.txt (one tag per line), log: sync.log, lock: lock.
Uploads only our own model files + model-generated takes (whitelist below). Never touches repo visibility.
"""
import datetime, fcntl, os, re, shutil, subprocess, sys

REPO = "oyekamal/phonics-models"
HOME = os.path.expanduser("~")
CACHE = os.path.join(HOME, ".cache/phonics-hf-sync")
STATE, LOG, LOCK = (os.path.join(CACHE, n) for n in ("uploaded.txt", "sync.log", "lock"))
STAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_upload")
R2 = "~/kamal/phonics-model/round2"
SP = f"{R2}/speaker_r10"
OK_EXT = {".onnx", ".json", ".ckpt", ".wav", ".tsv", ".txt", ".md"}
CKPT_MAX = 1_500_000_000  # bytes; earlier uploads had ~0.9 GB ckpts


def log(msg):
    os.makedirs(CACHE, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


# ---- pure logic (self-checked) ----
def is_new(tag, uploaded):
    return tag not in uploaded


def bake_ready(tag, best_link, has_best_clean, log_text):
    """Bake of speaker `tag` is usable: BEST symlink points at it, best_clean.json exists, and the
    bake log (if any) ends with BAKE_DONE. A still-running or missing bake -> False."""
    if os.path.basename(best_link.rstrip("/")) != f"{tag}fix_p228" or not has_best_clean:
        return False
    return log_text is None or "BAKE_DONE" in log_text


def parse_listener(txt):
    m = re.search(r"# winner: (\S+) (\d+mb)\s+file (\S+)", txt)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def self_check():
    assert is_new("speaker:Y9_250", {"speaker:Y_1000"}) and not is_new("speaker:Y_1000", {"speaker:Y_1000"})
    assert not bake_ready("Y9_250", "Y_1000fix_p228", True, "BAKE_DONE")       # BEST still old
    assert not bake_ready("Y9_250", "Y9_250fix_p228", False, None)             # no best_clean yet
    assert not bake_ready("Y9_250", "Y9_250fix_p228", True, "cons-y ...\n")    # still running
    assert bake_ready("Y9_250", "Y9_250fix_p228", True, "x\nBAKE_DONE\n")
    assert bake_ready("Y_1000", "Y_1000fix_p228", True, None)                  # old bake, no log
    assert parse_listener("# winner: X1 3mb  file /a/b/c.onnx  (3.01 MB)") == ("X1", "3mb", "/a/b/c.onnx")
    print("self-check OK")


# ---- io ----
def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ssh(script):
    r = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "spark", script], timeout=120)
    return r.returncode, r.stdout


def rsync(files, dest_dir):
    """files: list of (remote_path, relative_dest). Copies only these exact files."""
    for remote, rel in files:
        dst = os.path.join(dest_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        r = sh(["rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10", f"spark:{remote}", dst], timeout=3600)
        if r.returncode:
            raise RuntimeError(f"rsync {remote}: {r.stderr.strip()[:200]}")


def upload(folder, path_in_repo):
    for root, _, fs in os.walk(folder):  # safety: model files and takes only
        for f in fs:
            assert os.path.splitext(f)[1].lower() in OK_EXT, f"refusing to upload {f}"
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=folder, path_in_repo=path_in_repo, repo_id=REPO, repo_type="model",
                          commit_message=f"sync {path_in_repo}")


def sync_speaker(uploaded, day):
    code, out = ssh(f"cd {SP}; cat res/BEST_SPEAKER.txt; echo @@; readlink res/bake/BEST; echo @@")
    if code:
        return log("speaker: cannot read BEST on spark")
    parts = out.split("@@")
    tag, link = parts[0].strip().split()[0], parts[1].strip()
    key = f"speaker:{tag}"
    if not is_new(key, uploaded):
        log(f"speaker {tag}: already uploaded")
        if f"ckpt:{tag}" not in uploaded and tag not in ("Y_1000", "Y6_500"):
            sync_ckpt(tag, uploaded, day)
        return
    T = f"{tag}fix_p228"
    code, out = ssh(f"cd {SP}; test -s res/bake/{T}/best_clean.json && ls res/bake/{T}/best_clean | grep -q wav && echo HAS; "
                    f"echo @@; tail -c 400 logs/bake_{tag}.log 2>/dev/null || echo NOLOG; echo @@; "
                    f"grep '^{tag}x3:' logs/vowtest.txt | tail -1; echo @@; grep '^{tag.replace('_','')}:' logs/ruler.txt | tail -1; "
                    f"echo @@; ls -l exports/{tag}_fixnoise.onnx exports/{tag}.onnx.json >/dev/null && echo EXP")
    p = [x.strip() for x in out.split("@@")]
    logtxt = None if p[1] == "NOLOG" else p[1]
    if not bake_ready(tag, link, p[0] == "HAS", logtxt):
        return log(f"speaker {tag}: bake not ready (BEST->{link}), skipped")
    if p[4] != "EXP":
        return log(f"speaker {tag}: exports missing, skipped")
    m = re.match(r"(.+)_(\d+)$", tag)
    run, step = m.group(1), m.group(2)
    dest = os.path.join(STAGE, day, "speaker", tag)
    files = [(f"{SP}/exports/{tag}_fixnoise.onnx", f"exports/{tag}_fixnoise.onnx"),
             (f"{SP}/exports/{tag}.onnx.json", f"exports/{tag}.onnx.json"),
             (f"{SP}/exports/{tag}_fixnoise.onnx.json", f"exports/{tag}_fixnoise.onnx.json")]
    b = f"res/bake/{T}"
    for f in ("best.json", "best_clean.json", "phonrec.tsv"):
        files.append((f"{SP}/{b}/{f}", f"{b}/{f}"))
    code, wl = ssh(f"cd {SP}/{b}/best_clean && ls *.wav")
    for w in wl.split():
        files.append((f"{SP}/{b}/best_clean/{w}", f"{b}/best_clean/{w}"))
    ck_rel = f"runs/{run}/ckpts/step{step}.ckpt"
    ckpt = True  # uploaded in a second step (slow link), see sync_ckpt
    shutil.rmtree(dest, ignore_errors=True)
    rsync(files, dest)
    with open(os.path.join(dest, "README.md"), "w") as f:
        f.write(f"# speaker {tag} (internal sync)\n\nBest speaker picked on spark by the autopilot gate, synced {day}.\n\n"
                f"- vowtest 3-draw: {p[2] or 'n/a'}\n- ruler: {p[3] or 'n/a'}\n"
                f"- exports/: fixnoise ONNX (app model) + Piper json; res/bake/{T}/: baked best takes (best_clean wavs, model-generated) + json/tsv"
                f"{'; ' + ck_rel if ckpt else ''}.\n- No dataset audio in this folder.\n")
    upload(dest, f"internal/{day}/speaker/{tag}")
    mark(key, uploaded)
    log(f"speaker {tag}: uploaded {len(files)} files to internal/{day}/speaker/{tag}; {p[2]}; {p[3]}")
    sync_ckpt(tag, uploaded, day)


def sync_ckpt(tag, uploaded, day):
    """Checkpoint goes after the model/takes so a slow link never delays the model itself."""
    key = f"ckpt:{tag}"
    if not is_new(key, uploaded):
        return
    run, step = re.match(r"(.+)_(\d+)$", tag).groups()
    rel = f"runs/{run}/ckpts/step{step}.ckpt"
    code, sz = ssh(f"stat -c %s {SP}/{rel}")
    if code or not sz.strip().isdigit() or int(sz) > CKPT_MAX:
        return log(f"ckpt {tag}: missing or too big, skipped")
    dest = os.path.join(STAGE, day, "speaker", tag + "_ckpt_stage")
    shutil.rmtree(dest, ignore_errors=True)
    rsync([(f"{SP}/{rel}", rel)], dest)
    upload(dest, f"internal/{day}/speaker/{tag}")
    shutil.rmtree(dest, ignore_errors=True)  # laptop disk is tight; HF has it
    mark(key, uploaded)
    log(f"ckpt {tag}: uploaded {rel} to internal/{day}/speaker/{tag}")


def sync_listener(uploaded, day):
    code, out = ssh(f"cat {R2}/listener_v9/BEST_LISTENER.txt")
    w = parse_listener(out) if code == 0 else None
    if not w:
        return log("listener: cannot read BEST_LISTENER on spark")
    name, size, onnx = w
    key = f"listener:{name}_{size}"
    if not is_new(key, uploaded):
        return log(f"listener {name} {size}: already uploaded")
    d = os.path.dirname(onnx)
    code, ok = ssh(f"test -s {onnx} && echo OK; ls {R2}/listener_v7/preds/calib_{name}_{size}.json 2>/dev/null")
    if "OK" not in ok:
        return log(f"listener {name} {size}: onnx missing, skipped")
    dest = os.path.join(STAGE, day, "listener", f"{name}_{size}")
    files = [(onnx, os.path.basename(onnx)), (f"{d}/tiny_info.json", "tiny_info.json")]
    if "calib_" in ok:
        files.append((f"{R2}/listener_v7/preds/calib_{name}_{size}.json", f"calib_{name}_{size}.json"))
    shutil.rmtree(dest, ignore_errors=True)
    rsync(files, dest)
    with open(os.path.join(dest, "BEST_LISTENER.txt"), "w") as f:
        f.write(out)  # includes winner + all candidate scores
    upload(dest, f"internal/{day}/listener/{name}_{size}")
    mark(key, uploaded)
    log(f"listener {name} {size}: uploaded {len(files)+1} files to internal/{day}/listener/{name}_{size}")


def mark(key, uploaded):
    uploaded.add(key)
    with open(STATE, "a") as f:
        f.write(key + "\n")


def main():
    os.makedirs(CACHE, exist_ok=True)
    lk = open(LOCK, "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return  # another run is active
    try:
        if sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "spark", "true"], timeout=30).returncode:
            return  # spark unreachable: quiet
    except subprocess.TimeoutExpired:
        return
    uploaded = set(open(STATE).read().split()) if os.path.exists(STATE) else set()
    day = datetime.date.today().isoformat()
    for fn in (sync_speaker, sync_listener):
        try:
            fn(uploaded, day)
        except Exception as e:
            log(f"{fn.__name__} ERROR {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    self_check() if "--self-check" in sys.argv else main()
