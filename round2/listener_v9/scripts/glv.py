"""GAUNTLET L (2026-12-21): a stronger correct/wrong head for the big teacher.  tf5 is ALREADY a pretrained SSL teacher (facebook/wav2vec2-xlsr-53-espeak-cv-ft fine-tuned, layer mix, mean+attentive pooling,
48-way sound head, per-sound verifier on the POOLED 2048-d feature).  What it does not have: a verifier that looks at the FRAMES (where a vowel after the consonant, or an artefact, lives) and a GOP-style phone posterior.
This script keeps the tf encoder frozen and trains a frame-level verifier conditioned on the asked sound:
   per frame: layer-mixed encoder state (1024) [+ phone posteriors of the ORIGINAL frozen xlsr-espeak CTC model (learned GOP: target phone vs competitors, vowel after the target)]
   + asked-sound embedding added to every frame -> 2 small transformer layers -> pooling by an asked-sound query + max -> joined with the old pooled-feature verifier inputs -> p(correct).
Training rows = EXACTLY verify12.py's rows (true / near-partner / top-wrong / random asks; artefact, added-vowel, two-sound, letter-name, muh, AVn, AVc [, phone-ised] BAD rows; train speakers only).
Model picking = p7 pool (pairs7 val + nnval, speaker-disjoint validation) only.  T2 / g3 are never read by `train` except to WRITE predictions (t2/preds/teacher_NAME__t2.npz) for the frozen scorers.
   python -I glv.py feats --base tf5 [--muh 6000 --avc 6000 --php 0]        -> work/gl/train_BASE.pt, work/gl/eval_BASE_{t2,p7}.pt   (GPU, ~30-40 min)
   python -I glv.py train NAME --base tf5 [--arch frame|pooled] [--ctc 1]     -> runs/NAME/head.pt + t2/preds/teacher_NAME__{t2,p7}.npz
Memory guard: exits if MemAvailable < 40 GB."""
import os, sys, json, argparse, pickle, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
HERE9 = os.path.dirname(os.path.abspath(__file__)); V9R = os.path.dirname(HERE9); V7R = os.path.join(os.path.dirname(V9R), "listener_v7"); V7S = os.path.join(V7R, "scripts")
sys.path.insert(0, V7S); sys.path.insert(0, HERE9)
ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("name", nargs="?", default=""); ap.add_argument("--base", default="tf5"); ap.add_argument("--data", default="hil,r2,r3,chk"); ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--muh", type=int, default=6000); ap.add_argument("--avc", type=int, default=6000); ap.add_argument("--php", type=int, default=0); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--arch", default="frame"); ap.add_argument("--ctc", type=int, default=1); ap.add_argument("--lr", type=float, default=7e-4); ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--tag", default="")
ap.add_argument("--artw", type=float, default=2.0, help="weight of BAD rows asked as their intended sound (verify12: 2.0)")
a = ap.parse_args(); dev = "cuda"; GL = os.path.join(V9R, "work", "gl"); os.makedirs(GL, exist_ok=True); TAG = a.base + a.tag
def memguard():
    av = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1048576
    if av < 40: raise SystemExit(f"MemAvailable {av} GB < 40: stopping")
    return av
def frames_mask(lo, hi, Fr=49):
    c = torch.arange(Fr) * 320 + 200; m = (c[None] >= lo[:, None]) & (c[None] < hi[:, None]); m[m.sum(1) == 0] = True; return m

class Verif(nn.Module):   # verify12.py's pooled verifier (control: --arch pooled; also loads runs/BASE/verifier.pt states)
    def __init__(s, mu, sd, D=2048):
        super().__init__(); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 384), nn.GELU()); s.emb = nn.Embedding(47, 64); s.net = nn.Sequential(nn.Linear(384 + 64 + 5, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1)); s.register_buffer("mu", mu.clone()); s.register_buffer("sd", sd.clone())
    def base(s, f, lg, k):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        return torch.cat([s.f((f - s.mu) / s.sd), s.emb(k), lpk, mx, lpk - mx, lp[:, 47:48], (lp[:, :47] > lpk).float().sum(1, keepdim=True) / 47], 1)
    def forward(s, f, lg, k, h=None, c=None, m=None): return s.net(s.base(f, lg, k)).squeeze(1)
class FVerif(Verif):
    def __init__(s, mu, sd, V, Fr, HD, use_ctc=True, d=256):
        super().__init__(mu, sd); s.use_ctc = use_ctc; s.d = d; s.hn = nn.LayerNorm(HD); s.hp = nn.Linear(HD, d - (64 if use_ctc else 0)); s.cp = nn.Linear(V, 64) if use_ctc else None
        s.pos = nn.Parameter(torch.zeros(Fr, d)); s.kf = nn.Linear(64, d); s.q = nn.Linear(64, d)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 512, 0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        s.net = nn.Sequential(nn.Linear(384 + 64 + 5 + 2 * d, 384), nn.GELU(), nn.Dropout(0.2), nn.Linear(384, 1))
    def forward(s, f, lg, k, h, c, m):
        b = s.base(f, lg, k); e = s.emb(k); z = s.hp(F.dropout(s.hn(h), 0.2, s.training))
        if s.use_ctc: z = torch.cat([z, s.cp(c.exp())], -1)
        z = s.tr(z + s.pos[None, :z.shape[1]] + s.kf(e)[:, None], src_key_padding_mask=~m)
        at = ((z * s.q(e)[:, None]).sum(-1) / s.d ** 0.5).masked_fill(~m, -1e4).softmax(1); pooled = (z * at[..., None]).sum(1); mx = z.masked_fill(~m[..., None], -1e4).max(1).values
        return s.net(torch.cat([b, pooled, mx], 1)).squeeze(1)
def load_head(name, base):
    """name == base -> the base teacher's own pooled verifier (runs/BASE/verifier.pt); else runs/NAME/head.pt. returns (list of modules, arch, use_ctc)"""
    if name == base:
        vk = torch.load(os.path.join(V9R, "runs", base, "verifier.pt"), map_location="cpu"); ms = []
        for st_ in vk["states"]: m_ = Verif(vk["mu"].float(), vk["sd"].float()); m_.load_state_dict({k: v.float() for k, v in st_.items()}, strict=False); ms.append(m_.to(dev).eval())
        return ms, "pooled", 0
    hk = torch.load(os.path.join(V9R, "runs", name, "head.pt"), map_location="cpu", weights_only=False); ms = []
    for st_ in hk["states"]:
        m_ = FVerif(hk["mu"], hk["sd"], hk["V"], hk["Fr"], hk["HD"], bool(hk["ctc"])) if hk["arch"] == "frame" else Verif(hk["mu"], hk["sd"]); m_.load_state_dict(st_); ms.append(m_.to(dev).eval())
    return ms, hk["arch"], hk["ctc"]

# ------------------------------------------------------------------ feats / g3
if a.stage in ("feats", "g3"):
    from lib6 import *
    import ds11, ds12
    from data import SegData, Pack, finish, collate, fit_window
    from model import Listener, snapshot
    from transformers import AutoModelForCTC
    print("mem avail", memguard(), flush=True)
    model = Listener("xlsr", pretrained=False, mask_p=0.0).to(dev); model.load_state_dict(torch.load(os.path.join(V9R, "runs", a.base, "final.pt"), map_location="cpu")); model.eval()
    ctc = AutoModelForCTC.from_pretrained(snapshot("xlsr")).to(dev).eval(); ctc.config.mask_time_prob = 0.0; ctc.config.apply_spec_augment = False
    chk_done = [False]; PROJ = [None, None]
    @torch.no_grad()
    def E(x, lo, hi):
        x, lo, hi = x.to(dev), lo.to(dev), hi.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            H = torch.stack(model.enc(x, output_hidden_states=True).hidden_states, 0).float(); h = (F.softmax(model.lw, 0)[:, None, None, None] * H).sum(0); del H
            Fr = h.shape[1]; c = torch.arange(Fr, device=dev) * 320 + 200; m = (c[None] >= lo[:, None]) & (c[None] < hi[:, None]); m[m.sum(1) == 0] = True; mf = m.float()[..., None]
            mean = (h * mf).sum(1) / mf.sum(1); at = F.softmax(model.att(h).squeeze(-1).masked_fill(~m, -1e4), 1)[..., None]; f = torch.cat([mean, (h * at).sum(1)], -1); lg = model.head(f)
            cl = ctc(x).logits.float().log_softmax(-1)
            if not chk_done[0]:
                lg2, f2 = model(x, lo, hi, return_feat=True); d = float((lg.float() - lg2.float()).abs().max()); print("forward check max |dlogit|", d, "frames", Fr, "ctc vocab", cl.shape[-1], flush=True); assert d < 0.15, d; chk_done[0] = True
        if PROJ[0] is not None: h = (h.float() - PROJ[0]) @ PROJ[1]   # PCA-384 of the frame state (fitted on p7 validation frames, no labels): keeps the training rows at ~7 GB instead of 13 GB
        return f.float().cpu(), lg.float().cpu(), h.half().cpu(), cl.half().cpu(), lo.cpu(), hi.cpu()
    def cat(parts): return tuple(torch.cat([p[i] for p in parts]) for i in range(6))
    class Sink:   # training rows go straight to disk (np.memmap, fp16): the process stays small on the shared box
        def __init__(s, nmax, sfx):
            s.pf = f"{GL}/train_{TAG}{sfx}_parts.pt"; s.parts = torch.load(s.pf, weights_only=False) if os.path.exists(s.pf) else {}   # RESUMABLE: finished chunks (name -> meta) survive a memory-guard stop
            om = (lambda p, m, dt, sh: np.load(p, mmap_mode="r+")) if s.parts else np.lib.format.open_memmap; s.n = sum(len(p["y"]) for p in s.parts.values())
            s.F = om(f"{GL}/train_{TAG}{sfx}_f.npy", "w+", np.float16, (nmax, 2048)); s.H = om(f"{GL}/train_{TAG}{sfx}_h.npy", "w+", np.float16, (nmax, 49, 384)); s.C = om(f"{GL}/train_{TAG}{sfx}_c.npy", "w+", np.float16, (nmax, 49, 392))
            s.reset(); print("sink: resumed chunks", list(s.parts), "rows", s.n, flush=True)
        def reset(s): s.lg, s.lo, s.hi, s.y, s.ask, s.kind, s.sub = [], [], [], [], [], [], []
        def has(s, name): return name in s.parts
        def close(s, name):
            s.F.flush(); s.H.flush(); s.C.flush(); s.parts[name] = dict(lg=torch.cat(s.lg), lo=torch.cat(s.lo), hi=torch.cat(s.hi), y=np.concatenate(s.y), ask=np.concatenate(s.ask), kind=np.array(s.kind), sub=np.array(s.sub)); torch.save(s.parts, s.pf + ".tmp"); os.replace(s.pf + ".tmp", s.pf); s.reset()
        def put(s, ft, y, ask, kind, sub, keep=None):
            f, lg, h, c, lo, hi = ft; y = np.asarray(y); ask = np.asarray(ask)
            if keep is not None: f, lg, h, c, lo, hi, y, ask = f[keep], lg[keep], h[keep], c[keep], lo[keep], hi[keep], y[keep.numpy()], ask[keep.numpy()]
            n = len(y); sub = [sub] * n if isinstance(sub, str) else list(np.asarray(sub)[keep.numpy()] if keep is not None else sub)
            s.F[s.n:s.n + n] = f.numpy().astype(np.float16); s.H[s.n:s.n + n] = h.numpy(); s.C[s.n:s.n + n] = c.numpy(); s.lg.append(lg); s.lo.append(lo); s.hi.append(hi); s.y.append(y); s.ask.append(ask); s.kind += [kind] * n; s.sub += sub; s.n += n
    class WD(torch.utils.data.Dataset):   # verify12.feats(aug=True) clip preparation, in loader workers (same per-clip rng: seed * 100003 + clip index)
        def __init__(s, waves, ys, seed): s.w, s.y, s.seed = waves, ys, seed
        def __len__(s): return len(s.w)
        def __getitem__(s, i):
            rng = np.random.default_rng(s.seed * 100003 + i); x = s.w[i]; x = prep(x) if rng.random() < .7 else x / (np.abs(x).max() + 1e-9) * .9; w, l, h = finish(x, rng, True, 1.0); return torch.as_tensor(np.asarray(w)), int(l), int(h), int(s.y[i])
    def from_ds(dsx, idx, kind, sub, yoff=0, workers=3, pl=False, subs=None, chunk=9000):
        idx = list(idx)
        for c0 in range(0, len(idx), chunk):   # resumable chunks: a memory-guard stop loses at most one chunk
            name = f"{sub}_{c0 // chunk}"
            if SK.has(name): continue
            part = idx[c0:c0 + chunk]; ld = torch.utils.data.DataLoader(torch.utils.data.Subset(dsx, part), batch_size=96, num_workers=workers, collate_fn=collate, worker_init_fn=lambda i: torch.set_num_threads(1)); n0 = SK.n; pos = 0
            for k, (x, lo, hi, y) in enumerate(ld):
                ft = E(x, lo, hi); y = y.numpy() - yoff; keep = None
                if pl: p_ = y >= 1000; y = np.where(p_, y - 1000, y); keep = torch.tensor(~p_ | (ft[1][:, :47].argmax(1).numpy() == y))   # PL cuts only when the teacher top-1 agrees
                SK.put(ft, y, y, kind, sub if subs is None else [subs[j] for j in part[pos:pos + len(y)]], keep); pos += len(y)
                if k % 20 == 0: memguard()
            SK.close(name); print("rows", name, SK.n - n0, time.strftime("%T"), "mem", memguard(), flush=True)
    def feats(waves, ys, kind, subs, seed): from_ds(WD(waves, ys, seed), range(len(waves)), kind, f"feats{seed}", subs=subs)
    # ---- eval sets first (small): T2 + p7 rows through the SCORER's window (same path as score_t2.py big mode). Features only; no label is used here.
    def window(wave):   # = listener_v6/export/scorer.py ListenerScorer.window
        Wn = 16000; B, T = wave.shape; x = wave - wave.mean(1, keepdim=True); x = x / (x.std(1, keepdim=True) + 1e-7)
        if T > Wn:
            e = F.avg_pool1d((x ** 2)[:, None], 8000, stride=160, padding=4000)[:, 0] if T >= 8000 else (x ** 2)
            c = (e.argmax(1) * 160).clamp(min=0); s = (c - Wn // 2).clamp(min=0); s = torch.minimum(s, torch.full_like(s, T - Wn))
            x = torch.stack([x[i, s[i]:s[i] + Wn] for i in range(B)]); lo = torch.zeros(B, dtype=torch.long); hi = lo + Wn
        else:
            off = (Wn - T) // 2; x = F.pad(x, (off, Wn - T - off)); lo = torch.full((B,), off); hi = lo + T
        return x, lo, hi
    if a.stage == "g3":   # glv.py g3 NAME[,NAME2..] --base tf5 : big-teacher version of gb_g3.py (own ask on every g3 row, near-wrong ask on the phone-ised NNCES child rows). Thresholds = S25 per sound, x=0.10, fitted on the p7 pool only (analyze_t2.Pool).
        sys.path.insert(0, V7R + "/export"); from listener_v4_features import trim
        sys.argv = sys.argv[:1]; import analyze_t2 as A
        from evalsets import NEAR_KEYS
        pc_ = torch.load(f"{GL}/pca_{TAG}.pt"); PROJ[0], PROJ[1] = pc_["mean"].to(dev), pc_["P"].to(dev)
        rows = pickle.load(open(V9R + "/g3/g3_rows.pkl", "rb")) + pickle.load(open(V9R + "/g3/g3nnph_rows.pkl", "rb")); ws = [w for r in rows for w in r["waves"]]; parts = []
        for i in range(0, len(ws), 48):
            b = [window(torch.tensor(np.asarray(w, np.float32))[None]) for w in ws[i:i + 48]]; parts.append(E(torch.cat([t[0] for t in b]), torch.cat([t[1] for t in b]), torch.cat([t[2] for t in b])))
        f, lg, h, c, lo, hi = cat(parts); M_ = frames_mask(lo, hi, h.shape[1]); print("g3 feats", len(ws), flush=True)
        def feat(x):
            x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400; nf = 0.0
            if n >= 3: e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
            S = np.abs(np.fft.rfft(x)) ** 2; cs = np.cumsum(S) / (S.sum() + 1e-12); return nf, float(np.searchsorted(cs, 0.95) * 16000 / 2 / len(cs))
        NFRO = np.array([feat(trim(w)) for w in ws]); fn = V9R + "/g3/GL_SCORES.tsv"; new = not os.path.exists(fn); out = open(fn, "a")
        if new: out.write("\t".join(["gid", "draw", "model", "kind", "ask", "pc", "thr_ship", "acc_ship"]) + "\n")
        for name in a.name.split(","):
            ms, arch, use_ctc = load_head(name, a.base); pool = A.Pool(["p7"], [np.load(f"{A.T}/preds/teacher_{name}__p7.npz")["pc"][:, 0].astype(float)]); thr = pool.fit("S", 0.10, k0=25.0)
            cond = np.where(pool.is_phone(NFRO[:, 0], NFRO[:, 1]), "phone", "clean"); rng = np.random.default_rng(3); rec = []; wi = 0
            for r in rows:
                near = [S2I[x] for x in NEAR_KEYS.get(r["sound"], []) if x in S2I]; wa = int(near[rng.integers(len(near))]) if near else None
                for d in range(len(r["waves"])):
                    for kind, ask in (("own", r["ask"]), ("near", wa)):
                        if ask is None or (kind == "near" and r["part"] != "NNP"): continue
                        rec.append((r["gid"], d, kind, int(ask), wi))
                    wi += 1
            J = np.array([t[4] for t in rec]); K = np.array([t[3] for t in rec]); pcs = np.zeros(len(rec))
            with torch.no_grad():
                for b0 in range(0, len(rec), 1024):
                    j = torch.as_tensor(J[b0:b0 + 1024]); k = torch.tensor(K[b0:b0 + 1024], device=dev); fr_ = (h[j].to(dev).float(), c[j].to(dev).float() if use_ctc else None, M_[j].to(dev)) if arch == "frame" else (None, None, None)
                    pcs[b0:b0 + 1024] = torch.stack([torch.sigmoid(m_(f[j].to(dev), lg[j].to(dev), k, *fr_).float()) for m_ in ms]).mean(0).cpu().numpy()
            th = thr(cond[J], K)
            for t, p_, t_ in zip(rec, pcs, th): out.write("\t".join(str(v) for v in (t[0], t[1], "teacher_" + name, t[2], t[3], f"{p_:.6f}", f"{t_:.6f}", int(p_ >= t_))) + "\n")
            out.flush(); print("teacher_" + name, "g3 done", len(rec), flush=True)
        sys.exit(0)
    def eval_set(rows, out):
        if os.path.exists(out): return
        uniq, widx = {}, []
        for r in rows:
            k = id(r["wave"])
            if k not in uniq: uniq[k] = (len(uniq), r["wave"])
            widx.append(uniq[k][0])
        ws = [w for _, w in sorted(uniq.values(), key=lambda t: t[0])]; parts = []
        for i in range(0, len(ws), 48):
            b = [window(torch.tensor(np.asarray(w, np.float32))[None]) for w in ws[i:i + 48]]; parts.append(E(torch.cat([t[0] for t in b]), torch.cat([t[1] for t in b]), torch.cat([t[2] for t in b])))
        f, lg, h, c, lo, hi = cat(parts); torch.save(dict(f=f, lg=lg, h=h, c=c, lo=lo, hi=hi, widx=np.array(widx), ask=np.array([r["ask"] for r in rows])), out); print("eval feats", out, len(ws), "waves", len(rows), "rows", flush=True)
    sfx = "_smoke" if a.smoke else ""
    eval_set(pickle.load(open(V9R + "/t2/t2_rows.pkl", "rb")), f"{GL}/eval_{TAG}_t2{sfx}.pt")
    eval_set([r for r in pickle.load(open(V7R + "/work/pairs7.pkl", "rb")) if r["set"] in ("val", "nnval")], f"{GL}/eval_{TAG}_p7{sfx}.pt")
    Ep = torch.load(f"{GL}/eval_{TAG}_p7{sfx}.pt", weights_only=False); mk = frames_mask(Ep["lo"], Ep["hi"], Ep["h"].shape[1]); X = Ep["h"][mk].float().to(dev); mean = X.mean(0, keepdim=True); ev, evec = torch.linalg.eigh(((X - mean).T @ (X - mean) / len(X)).double())
    PROJ[0], PROJ[1] = mean, evec[:, -384:].float(); print("PCA-384 on", len(X), "p7 frames keeps", round(float(ev[-384:].sum() / ev.sum()), 4), "of the variance", flush=True); del Ep, X
    # ---- training rows: verify12.py, line for line, with frame features kept
    from evalsets import NEAR_KEYS
    D = set(a.data.split(",")); reps = a.reps if not a.smoke else 4
    reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; neg = [json.loads(l) for l in open(os.path.join(V6, "neg6.jsonl"))]
    tr = [r for r in reg if r["split"] == "train" and ((r["arm"] == "base" and (r["src"] != "hillenbrand" or "hil" in D)) or r["arm"] in D)]
    if a.smoke: tr = tr[::20]
    for r in tr: r["wave"] = load16(r["path"])
    st = [dict(wave=load16(r["path"]), sid=r["intended"]) for r in neg if r["split"] == "train" and r["kind"] != "jugnu_known_wrong"]
    if a.smoke: st = st[::20]
    vow = [r["wave"] for r in tr if r["sid"] in ("short-u", "r-er", "short-i", "short-e", "short-o", "schwa") and len(r["wave"]) < 0.9 * SR]
    rng = np.random.default_rng(5); SK = Sink(118000 if not a.smoke else 3000, sfx)
    rw = [r["wave"] for r in tr for _ in range(reps // 4)]; ry = [S2I[r["accept"][int(rng.integers(len(r["accept"])))]] for r in tr for _ in range(reps // 4)]
    feats(rw, ry, "true", ["true"] * len(ry), 0); del rw
    dw, dy, dsub = [], [], []
    for _ in range(len(tr) * reps // 8):
        r = tr[int(rng.integers(len(tr)))]; x = r["wave"]; u = rng.random()
        if u < .4: k = list(ARTS)[int(rng.integers(len(ARTS)))]; x = artefact(x, k, rng); sub = "art:" + k
        elif u < .75 and r["sid"] in CONSONANT and vow: x = added_vowel(x, vow[int(rng.integers(len(vow)))], rng); sub = "av"
        else: o = tr[int(rng.integers(len(tr)))]; x = two_sounds(prep(x)[:int(.6 * SR)], prep(o["wave"])[:int(.6 * SR)], rng); sub = "two"
        dw.append(x); dy.append(S2I[r["sid"]]); dsub.append(sub)
    feats(dw, dy, "bad", dsub, 1); del dw
    y_ = [S2I[r["sid"]] for r in st for _ in range(reps // 2)]; feats([r["wave"] for r in st for _ in range(reps // 2)], y_, "bad", ["neg6"] * len(y_), 2)
    packs = [Pack(os.path.join(R2, "listener_v4", "work", n)) for n in ("so762", "cp")]; ds = SegData(packs, ("train",), True, None, 11, 1.0); idx = np.random.default_rng(6).choice(len(ds), 40000 if not a.smoke else 300, p=ds.weights)
    from_ds(ds, idx.tolist(), "true_phone", "true_phone")
    if a.muh > 0:
        cuts = ds11.unused_cuts(print); mh, av = ds11.Muh(cuts), ds11.AVn(cuts); n_ = a.muh // 2 if not a.smoke else 100
        from_ds(mh, np.random.default_rng(9).choice(len(mh), n_, p=mh.weights).tolist(), "bad", "muh", 2000); from_ds(av, np.random.default_rng(10).choice(len(av), n_, p=av.weights).tolist(), "bad", "avn", 2000)
    if a.avc > 0: avc = ds11.AVc(print); from_ds(avc, np.random.default_rng(11).choice(len(avc), a.avc if not a.smoke else 100, p=avc.weights).tolist(), "bad", "avc", 2000)
    if a.php > 0:
        cuts = ds11.unused_cuts(print); ph = ds12.PHP(cuts, print); pn = ds12.PHN(cuts)
        from_ds(ph, np.random.default_rng(12).choice(len(ph), a.php, p=ph.weights).tolist(), "true_phone", "php", 0, pl=True); from_ds(pn, np.random.default_rng(13).choice(len(pn), a.php // 3, p=pn.weights).tolist(), "bad", "phn", 2000)
    PP = list(SK.parts.values()); kind = np.concatenate([p["kind"] for p in PP])
    torch.save(dict(n=SK.n, lg=torch.cat([p["lg"] for p in PP]), lo=torch.cat([p["lo"] for p in PP]), hi=torch.cat([p["hi"] for p in PP]), y=np.concatenate([p["y"] for p in PP]), ask=np.concatenate([p["ask"] for p in PP]), kind=kind, sub=np.concatenate([p["sub"] for p in PP]), near=[[S2I[x] for x in NEAR_KEYS[s]] for s in SIDS], args=vars(a), pca_mean=PROJ[0].cpu(), pca_P=PROJ[1].cpu()), f"{GL}/train_{TAG}{sfx}.pt")
    torch.save({"mean": PROJ[0].cpu(), "P": PROJ[1].cpu()}, f"{GL}/pca_{TAG}{sfx}.pt"); print("saved train feats", SK.n, {k: int((kind == k).sum()) for k in set(kind)}, flush=True); sys.exit(0)

# ------------------------------------------------------------------ train
assert a.stage == "train" and a.name
sfx = "_smoke" if a.smoke else ""; OUT = os.path.join(V9R, "runs", a.name); os.makedirs(OUT, exist_ok=True); LOG = open(os.path.join(OUT, "train.log"), "a")
def P_(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P_("args", vars(a), "mem", memguard()); Tr = torch.load(f"{GL}/train_{TAG}{sfx}.pt", weights_only=False); Ev = {s: torch.load(f"{GL}/eval_{TAG}_{s}{sfx}.pt", weights_only=False) for s in ("p7", "t2")}
for E_ in Ev.values(): E_["h"] = torch.cat([((E_["h"][i:i + 512].to(dev).float() - Tr["pca_mean"].to(dev)) @ Tr["pca_P"].to(dev)).half().cpu() for i in range(0, len(E_["h"]), 512)])
if not os.path.exists(f"{GL}/pca_{TAG}.pt"): torch.save({"mean": Tr["pca_mean"], "P": Tr["pca_P"]}, f"{GL}/pca_{TAG}.pt")
N = Tr["n"]; mm = lambda k: np.load(f"{GL}/train_{TAG}{sfx}_{k}.npy", mmap_mode="r")
TF, TL, TH, TC = torch.from_numpy(np.asarray(mm("f")[:N]).astype(np.float32)).to(dev), Tr["lg"].to(dev), mm("h"), mm("c"); TM = frames_mask(Tr["lo"], Tr["hi"], TH.shape[1]); TY, TK, TA = Tr["y"], Tr["kind"], Tr["ask"]; V = TC.shape[-1]; Fr = TH.shape[1]; HD = TH.shape[-1]
mu, sd = TF.mean(0, keepdim=True), TF.std(0, keepdim=True) + 1e-4; near_arr = np.full((47, 5), -1)
for s in range(47): near_arr[s, :len(Tr["near"][s])] = Tr["near"][s]
near_n = np.array([len(x) for x in Tr["near"]])
true = np.where(np.isin(TK, ["true", "true_phone"]))[0]; bad = np.where(TK == "bad")[0]
tl = TL[torch.tensor(true, device=dev)].clone(); tl[torch.arange(len(true)), torch.tensor(TY[true], device=dev)] = -1e9; TOPW = tl[:, :47].argmax(1).cpu().numpy()
def pairs(rng):   # = verify12.pairs
    y = TY[true]; r = rng.random(len(true)); nn_ = near_arr[y, (rng.random(len(true)) * near_n[y]).astype(int)]; rnd = rng.integers(0, 47, len(true)); rnd = np.where(rnd == y, (rnd + 1) % 47, rnd)
    kk = np.where(r < .5, nn_, np.where(r < .7, TOPW, rnd))
    I = np.concatenate([true, true, bad, bad]); K = np.concatenate([TA[true], kk, TA[bad], rng.integers(0, 47, len(bad))]); T = np.concatenate([np.ones(len(true)), np.zeros(len(true)), np.zeros(len(bad)), np.zeros(len(bad))])
    W = np.concatenate([np.ones(len(true)), np.ones(len(true)), np.full(len(bad), a.artw), np.ones(len(bad)) * .5]); return I, K, T.astype(np.float32), W.astype(np.float32)
def fr(Hc, Cc, Mc, j):   # frame inputs of rows j (CPU fp16 -> GPU float)
    if isinstance(Hc, np.ndarray): o = np.argsort(j); inv = np.argsort(o); js = np.asarray(j)[o]; g = lambda X: torch.from_numpy(np.ascontiguousarray(X[js])).to(dev).float()[torch.as_tensor(inv, device=dev)]   # memmap rows, read in file order
    else: jt = torch.as_tensor(j); g = lambda X: X[jt].to(dev).float()
    return g(Hc), (g(Cc) if a.ctc else None), Mc[torch.as_tensor(j)].to(dev)
@torch.no_grad()
def score_set(models, E_):
    f, lg = E_["f"].to(dev), E_["lg"].to(dev); M_ = frames_mask(E_["lo"], E_["hi"], E_["h"].shape[1]); wi = E_["widx"]; ask = E_["ask"]; out = np.zeros(len(ask), np.float64)
    for b in range(0, len(ask), 2048):
        j = wi[b:b + 2048]; jj = torch.tensor(j, device=dev); k = torch.tensor(ask[b:b + 2048], device=dev); h, c, m = fr(E_["h"], E_["c"], M_, j) if a.arch == "frame" else (None, None, None)
        with torch.autocast("cuda", dtype=torch.bfloat16): o = torch.stack([torch.sigmoid(m_(f[jj], lg[jj], k, h, c, m).float()) for m_ in models]).mean(0)
        out[b:b + 2048] = o.cpu().numpy()
    return out
# p7 validation metric (speaker-disjoint): accept at macro wrong-accept 10% on the p7 pool, one global threshold
P7 = [r for r in pickle.load(open(V7R + "/work/pairs7.pkl", "rb")) if r["set"] in ("val", "nnval")] if not a.smoke else None
if P7 is not None: P7T = np.array([r["type"] for r in P7]); del P7
def p7_metric(s):
    if a.smoke: return 0.0
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 801))):
        ok = s >= t; wa = np.mean([ok[P7T == ty].mean() for ty in ("NEAR", "RAND", "AV", "ART", "LN") if (P7T == ty).any()])
        if wa <= 0.10: return float(ok[P7T == "pos"].mean())
    return 0.0
models = []
for seed in range(a.seeds):
    torch.manual_seed(seed); r_ = np.random.default_rng(100 + seed); m_ = (FVerif(mu.cpu(), sd.cpu(), V, Fr, HD, bool(a.ctc)) if a.arch == "frame" else Verif(mu.cpu(), sd.cpu())).to(dev); lr0 = a.lr if a.arch == "frame" else 1e-3; opt = torch.optim.AdamW(m_.parameters(), lr0, weight_decay=0.02); it = 0
    for ep in range(a.epochs):
        I, K, T, W = pairs(r_); perm = r_.permutation(len(I)); m_.train(); tot = 0; nb = 0; t0 = time.time()
        for b in range(0, len(I), a.bs):
            j = perm[b:b + a.bs]; ii = I[j]; jj = torch.tensor(ii, device=dev); h, c, m = fr(TH, TC, TM, ii) if a.arch == "frame" else (None, None, None)
            for g in opt.param_groups: g["lr"] = lr0 * (0.8 ** ep) * min(1.0, (it + 1) / 200)
            with torch.autocast("cuda", dtype=torch.bfloat16): o = m_(TF[jj], TL[jj], torch.tensor(K[j], device=dev), h, c, m).float()
            loss = (F.binary_cross_entropy_with_logits(o, torch.tensor(T[j], device=dev), reduction="none") * torch.tensor(W[j], device=dev)).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m_.parameters(), 1.0); opt.step(); tot += loss.item(); nb += 1; it += 1
            if a.smoke and nb > 5: break
        m_.eval(); P_(f"seed {seed} ep {ep} loss {tot/nb:.4f} p7 accept@WA10 {100*p7_metric(score_set([m_], Ev['p7'])):.1f} {time.time()-t0:.0f}s mem {memguard()}")
    models.append(m_.eval())
sp = score_set(models, Ev["p7"]); P_(f"ENSEMBLE of {len(models)} seeds: p7 accept@WA10 {100*p7_metric(sp):.1f}")
torch.save({"states": [m.state_dict() for m in models], "mu": mu.cpu(), "sd": sd.cpu(), "arch": a.arch, "ctc": a.ctc, "base": a.base, "V": V, "Fr": Fr, "HD": HD, "args": vars(a)}, os.path.join(OUT, "head.pt"))
for s in ("p7", "t2"):
    E_ = Ev[s]; q = torch.softmax(E_["lg"], -1).numpy()[E_["widx"]]; pc = sp if s == "p7" else score_set(models, E_)
    if not a.smoke: np.savez(f"{V9R}/t2/preds/teacher_{a.name}__{s}.npz", pc=pc[:, None].astype(np.float32), pa=q[np.arange(len(pc)), E_["ask"]][:, None].astype(np.float32), top1=q[:, :47].argmax(1))
P_("saved head + preds teacher_" + a.name)
