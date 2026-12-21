"""Clean-data allow-list guard (2026-12-21, Kamal: 'Retrain clean + hide now').
One file says which sources a PUBLIC listener may train / calibrate on: round2/clean_allowlist.json. Every clean loader passes its rows through guard() / CleanPack; anything not on the list RAISES
CleanViolation (it is not silently dropped), so a wrong flag or a new arm cannot leak in. Child speech and ReadingCraft / teacher clips are refused by a second, independent check (forbidden()).
  check(row, where) -> source id      guard(rows, where) -> rows      CleanPack(path) -> Pack whose not-allowed rows can never be drawn      split_of(spk) -> 'train' | 'dev'
  manifest(counts) / write_manifest(run_dir, ...) -> CLEAN_MANIFEST.json (what the run saw; the package builder refuses a run without it)."""
import os, re, sys, json, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); R2 = os.path.dirname(os.path.dirname(HERE))
ALLOW_PATH = os.environ.get("CLEAN_ALLOWLIST", os.path.join(R2, "clean_allowlist.json"))
A = json.load(open(ALLOW_PATH)); SRC = A["sources"]; ALLOW_MD5 = hashlib.md5(open(ALLOW_PATH, "rb").read()).hexdigest()
class CleanViolation(AssertionError): pass
# independent hard stops: never trainable in a clean build, whatever the allow-list file says
CHILD_TOKENS = ("child", "kid", "nnces", "early_literacy", "elit", "so762", "speechocean", "hillenbrand", "myst", "cslu")
RESTRICTED_TOKENS = ("readingcraft", "reading_craft", "human_teacher", "teacher_clip", "taleemabad", "jugnu")
MINOR_AGES = ("teens", "teen", "child", "children")
def forbidden(row):
    """reason string if the row is child speech or a ReadingCraft / teacher clip, else None. Looks at src, grp, age, spk, id and path."""
    txt = " ".join(str(row.get(k, "")) for k in ("src", "arm", "kind", "id", "path", "spk", "utt")).replace(os.path.dirname(R2), "").lower()   # the box's home dir is /home/taleemabad: strip the project root before the token scan
    for t in RESTRICTED_TOKENS:
        if t in txt: return "restricted source (%s)" % t
    if str(row.get("grp", "adult")).lower() != "adult": return "grp=%s (not adult)" % row.get("grp")
    age = row.get("age")
    if isinstance(age, (int, float)) and age < 18: return "age %s < 18" % age
    if isinstance(age, str) and age.lower() in MINOR_AGES: return "age bracket %s" % age
    for t in CHILD_TOKENS:
        if re.search(r"(^|[^a-z])%s" % re.escape(t), txt): return "child / unclear source token (%s)" % t
    return None
def vspk(s): return str(s).replace("vctk_", "")
_ROW_SRC = {rs: sid for sid, d in SRC.items() for rs in d.get("row_src", [])}; _PACK_SRC = {d["pack_src"]: sid for sid, d in SRC.items() if "pack_src" in d}
def check(row, where=""):
    """-> allow-list source id of this row. Raises CleanViolation if the row is not from an allow-listed source or is child / restricted."""
    f = forbidden(row)
    if f: raise CleanViolation(f"{where}: refused row ({f}): " + str({k: row.get(k) for k in ("id", "src", "spk", "grp", "age", "path")}))
    s = row.get("src")
    if s in _ROW_SRC:
        sid = _ROW_SRC[s]; d = SRC[sid]; p = str(row.get("path", "")).replace("\\", "/")
        if not any(("/" + root) in p for root in d["path_roots"]): raise CleanViolation(f"{where}: src {s} but path outside the allow-listed roots: {p}")
        if vspk(row.get("spk")) in d.get("deny_speakers", []): raise CleanViolation(f"{where}: speaker {row.get('spk')} is on the deny list of {sid}")
        return sid
    if s in _PACK_SRC:
        sid = _PACK_SRC[s]; rr = SRC[sid].get("row_rule", {})
        if "grp" in rr and row.get("grp") not in rr["grp"]: raise CleanViolation(f"{where}: {sid} row grp {row.get('grp')}")
        if "age_allowed" in rr and row.get("age") not in rr["age_allowed"]: raise CleanViolation(f"{where}: {sid} row age {row.get('age')} not allowed")
        return sid
    raise CleanViolation(f"{where}: source not on the clean allow-list: src={s!r} id={row.get('id')!r} path={row.get('path')!r}")
def allowed(row):
    try: check(row); return True
    except CleanViolation: return False
def guard(rows, where=""):
    rows = list(rows)
    for r in rows: check(r, where)
    return rows
DEV = set(SRC["vctk"]["dev_speakers"]); DENY_SPK = set(SRC["vctk"]["deny_speakers"])
def split_of(spk): return "dev" if vspk(spk) in DEV else "train"
def guard_split(rows, split, where=""):
    """guard() + every row's speaker must be in the wanted split (train rows may not hold dev speakers and the other way round)."""
    rows = guard(rows, where)
    for r in rows:
        if split_of(r["spk"]) != split: raise CleanViolation(f"{where}: speaker {r['spk']} is a {split_of(r['spk'])} speaker, wanted {split}")
    return rows
def clean_pack(path):
    """Pack for a clean build. The pack itself must be an allow-listed pack; rows that fail the row rule (e.g. Common Phone 'teens') get split = 'excluded', so no split filter can ever draw them; a row that is
    child / restricted inside an allowed pack is excluded the same way and counted. A pack that is not on the list raises."""
    sys.path.insert(0, os.path.join(R2, "listener_v4", "scripts")); from v4lib import Pack
    ap = os.path.abspath(path); ok = [sid for sid, d in SRC.items() if "pack" in d and os.path.abspath(os.path.join(os.path.dirname(R2), d["pack"])) == ap]
    if not ok: raise CleanViolation(f"pack not on the clean allow-list: {path}")
    pk = Pack(path); n_ex = collections.Counter(); idx = []
    for r in pk.idx:
        if r.get("src") not in _PACK_SRC or _PACK_SRC[r["src"]] != ok[0]: raise CleanViolation(f"pack {path}: row src {r.get('src')} does not belong to {ok[0]}")
        if allowed(r): idx.append(r)
        else: r = dict(r); n_ex[r["split"]] += 1; r["split"] = "excluded"; idx.append(r)
    pk.idx = idx; pk.clean_source = ok[0]; pk.excluded = dict(n_ex); return pk
def assert_pack_clean(pk, splits=("train",)):
    for r in pk.idx:
        if r["split"] in splits: check(r, "pack " + getattr(pk, "clean_source", "?"))
def write_manifest(run_dir, counts, extra=None):
    """CLEAN_MANIFEST.json = proof that a run was built by the clean loaders: allow-list version + md5, per-source row counts, parents (teacher / init) that must be clean too."""
    m = {"clean": True, "allowlist_version": A["version"], "allowlist_md5": ALLOW_MD5, "sources": counts, "release_licence": A["release_licence"]}; m.update(extra or {})
    json.dump(m, open(os.path.join(run_dir, "CLEAN_MANIFEST.json"), "w"), indent=1); return m
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def seal(run_dir, files):
    """after training: write the sha256 of the weight files into the manifest, so a manifest cannot be carried over to other weights (critic objection 2)."""
    p = os.path.join(run_dir, "CLEAN_MANIFEST.json"); m = json.load(open(p)); m["weights_sha256"] = {f: sha256(os.path.join(run_dir, f)) for f in files if os.path.exists(os.path.join(run_dir, f))}; json.dump(m, open(p, "w"), indent=1); return m
def require_clean_run(run_dir, sealed=False):
    p = os.path.join(run_dir, "CLEAN_MANIFEST.json")
    if not os.path.exists(p): raise CleanViolation(f"{run_dir} has no CLEAN_MANIFEST.json: it was not trained by the clean loaders")
    m = json.load(open(p))
    if not m.get("clean"): raise CleanViolation(f"{run_dir}: manifest not clean")
    for f, h in m.get("weights_sha256", {}).items():
        if sha256(os.path.join(run_dir, f)) != h: raise CleanViolation(f"{run_dir}/{f}: weights do not match the hash in the clean manifest")
    if sealed and not m.get("weights_sha256"): raise CleanViolation(f"{run_dir}: manifest is not sealed with weight hashes")
    if m.get("mix", {}).get("v6_gated_cutouts_used") and sealed: raise CleanViolation(f"{run_dir}: trained with cut-outs selected by the old v6 teacher (rounds 1-2); not releasable")
    for par in m.get("parents", []): require_clean_run(par, sealed)
    return m
