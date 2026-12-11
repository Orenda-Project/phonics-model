"""v5 verifier: p(correct | clip embedding, intended sound) trained on stored embeddings (extract.py) with hard negatives.
   python verifier.py FEATS_DIR OUT_JSON [--seeds 3]  -> trains, calibrates on the validation pool, evaluates on T1 / T2 / T3 / held-out children; also the v4-style baseline (classifier probability of the intended sound) on the same pool.
Training pairs (resampled every epoch): positives = clip with its own sound. Negatives = same clip asked as another sound (50% a sound that sounds alike, 20% the classifier's own top wrong sound,
30% any other), letter-name / added-vowel / Jugnu clips, noise, silence, babble (phones of many speakers glued), phone + long tail (added vowel) asked as their own sound."""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from evalsets import NEAR_KEYS, near_of, wthr, boot
NEARI = [[S2I[x] for x in NEAR_KEYS[s]] for s in SIDS]
ap = argparse.ArgumentParser(); ap.add_argument("feats"); ap.add_argument("out"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--save")
a = ap.parse_args()
Z = np.load(os.path.join(a.feats, "feats.npz"), allow_pickle=True)
def get(n, k): return Z[f"{n}__{k}"]
dev = "cuda"
def cat(names):
    F_ = np.concatenate([get(n, "F") for n in names]).astype(np.float32); L_ = np.concatenate([get(n, "L") for n in names]).astype(np.float32); return F_, L_
# ---------------- training pool
rows = []   # (F, L, y_true or -1, kind, weight)
def add(n, kind, w=1.0):
    if f"{n}__F" not in Z.files: return
    F_, L_ = get(n, "F"), get(n, "L"); y = get(n, "y"); rows.append((F_, L_, y.astype(int), np.full(len(y), kind), np.full(len(y), w, np.float32)))
add("T_phone", "true", 1.0); add("T_real", "true", 2.0); add("T_conv", "true", 0.7); add("T_conv_extra", "true", 0.5); add("T_neg", "neg", 1.0)
if "T_synth__F" in Z.files:
    ys = get("T_synth", "y"); kd = get("T_synth", "kind"); rows.append((get("T_synth", "F"), get("T_synth", "L"), ys.astype(int), np.where(kd == "added_vowel", "added", "neg"), np.ones(len(ys), np.float32)))
TF = torch.tensor(np.concatenate([r[0] for r in rows]).astype(np.float32)); TL = torch.tensor(np.concatenate([r[1] for r in rows]).astype(np.float32))
TY = np.concatenate([r[2] for r in rows]); TK = np.concatenate([r[3] for r in rows]); TW = np.concatenate([r[4] for r in rows])
N = len(TY); print("training rows", N, {k: int((TK == k).sum()) for k in set(TK)}, flush=True)
mu, sd = TF.mean(0, keepdim=True), TF.std(0, keepdim=True) + 1e-4

class Verif(nn.Module):
    def __init__(s, D=2048):
        super().__init__(); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 384), nn.GELU()); s.emb = nn.Embedding(47, 64)
        s.net = nn.Sequential(nn.Linear(384 + 64 + 5, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, f, lg, k):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        ex = torch.cat([lpk, mx, lpk - mx, lp[:, 47:48], (lp[:, :47] > lpk).float().sum(1, keepdim=True) / 47], 1)
        return s.net(torch.cat([s.f((f - mu.to(f.device)) / sd.to(f.device)), s.emb(k), ex], 1)).squeeze(1)

def make_pairs(rng):
    idx, k, t, w = [], [], [], []
    for i in range(N):
        pass
    return None
# vectorised pair sampling
rng0 = np.random.default_rng(0)
near_arr = np.full((47, 4), -1); 
for s in range(47): near_arr[s, :len(NEARI[s])] = NEARI[s]
near_n = np.array([len(x) for x in NEARI])
top_wrong = None
def pairs(rng):
    true = np.where(TK == "true")[0]; neg = np.where(TK == "neg")[0]; added = np.where(TK == "added")[0]
    I, K, T, W_ = [true], [TY[true]], [np.ones(len(true))], [TW[true]]
    # negatives for true clips
    r = rng.random(len(true)); kk = np.empty(len(true), int); y = TY[true]
    nn_ = near_arr[y, (rng.random(len(true)) * near_n[y]).astype(int)]
    tl = TL[true].clone(); tl[torch.arange(len(true)), torch.tensor(y)] = -1e9; tw = tl[:, :47].argmax(1).numpy()
    rnd = rng.integers(0, 47, len(true)); rnd = np.where(rnd == y, (rnd + 1) % 47, rnd)
    kk = np.where(r < 0.5, nn_, np.where(r < 0.7, tw, rnd)); I.append(true); K.append(kk); T.append(np.zeros(len(true))); W_.append(TW[true])
    # neg clips: asked as random sounds, and a near-ish ask
    I.append(neg); K.append(rng.integers(0, 47, len(neg))); T.append(np.zeros(len(neg))); W_.append(TW[neg] * 1.5)
    # added vowel: asked as own sound (wrong) and as a random one
    I.append(added); K.append(TY[added]); T.append(np.zeros(len(added))); W_.append(np.full(len(added), 1.0))
    I = np.concatenate(I); return I, np.concatenate(K), np.concatenate(T).astype(np.float32), np.concatenate(W_).astype(np.float32)

# ---------------- eval structures
def E(n): return get("E_" + n, "F").astype(np.float32), get("E_" + n, "L").astype(np.float32)
near = json.load(open(os.path.join(a.feats, "near.json")))
sets = {}
for n in ["T1", "T2", "T2conv", "T3neg", "VALreal", "VALneg"]: sets[n] = E(n) + (get("E_" + n, "y"),)
phs = {n: E(n) + (get("E_" + n, "y"),) for n in ["val_iso", "test_iso_all", "test_ctx_all", "test_iso_child", "test_ctx_child", "test_iso_adult_so", "test_iso_cp"] if f"E_{n}__F" in Z.files}
ids = {n: list(get("E_" + n, "ids")) for n in ["T1", "T2", "VALreal"]}
voice_T1 = get("E_T1", "voice")
rng_e = np.random.default_rng(11)
partner = {n: np.array([S2I[near_of(SIDS[y], rng_e)] for y in v[2]]) for n, v in phs.items()}
partner_rand = {n: (v[2] + 1 + rng_e.integers(0, 46, len(v[2]))) % 47 for n, v in phs.items()}

def score_all(fn):
    """fn(F, L, k) -> score array. returns dict of the quantities we need."""
    S = {}
    f, l, y = sets["T1"]; S["T1"] = fn(f, l, y)
    f, l, y = sets["T2"]; S["T2"] = fn(f, l, y)
    f, l, y = sets["VALreal"]; S["VALreal"] = fn(f, l, y)
    f, l, y = sets["T3neg"]; S["T3neg"] = fn(f, l, get("E_T3neg", "intended")); S["T3neg_method"] = get("E_T3neg", "method")
    f, l, y = sets["VALneg"]; S["VALneg"] = fn(f, l, get("E_VALneg", "intended"))
    for role, key in (("T3", "T3near"), ("calib", "VALnear")):
        sc = []
        for n in near:
            if n["role"] != role: continue
            src = n["src"]
            for nm in ("T1", "T2", "VALreal"):
                if src in ids[nm]:
                    j = ids[nm].index(src); sc.append(float(fn(sets[nm][0][j:j + 1], sets[nm][1][j:j + 1], np.array([n["intended"]]))[0])); break
        S[key] = np.array(sc)
    for n, (f, l, y) in phs.items(): S["ph_" + n] = (fn(f, l, y), fn(f, l, partner[n]), fn(f, l, partner_rand[n]))
    return S

def evaluate(S, tag):
    R = {"tag": tag}
    w_real = np.concatenate([S["VALneg"], S["VALnear"]]); sv = S["ph_val_iso"][1]
    wp = np.concatenate([np.full(len(w_real), 0.5 / len(w_real)), np.full(len(sv), 0.5 / len(sv))]); ws = np.concatenate([w_real, sv])
    thr = {x: wthr(ws, wp, x) for x in (0.10, 0.05)}; R["thr"] = thr
    w3 = np.concatenate([S["T3neg"], S["T3near"]]); w3t = np.concatenate([S["T3neg_method"], np.full(len(S["T3near"]), "near_miss")])
    c1 = S["T1"]; c2 = S["T2"]; m = voice_T1 != "wh_g002"
    for x in (0.10, 0.05):
        srt = np.sort(w3); kx = int(np.floor(x * len(w3)))
        for mode, t in (("honest", thr[x]), ("tuned", float(srt[len(w3) - kx - 1]))):
            R[f"{mode}@{int(x*100)}"] = {"t": t, "ac_T1": float((c1 > t).mean()), "ac_T1_ci": boot(lambda i: (c1[i] > t).mean(), len(c1)), "ac_T1_no_g002": float((c1[m] > t).mean()), "ac_T2": float((c2 > t).mean()),
                "aw_T3": float((w3 > t).mean()), "aw_by_type": {k: float((w3[w3t == k] > t).mean()) for k in sorted(set(w3t))},
                "child_iso_ac": float((S["ph_test_iso_child"][0] > t).mean()), "child_iso_aw_near": float((S["ph_test_iso_child"][1] > t).mean()), "child_iso_aw_rand": float((S["ph_test_iso_child"][2] > t).mean()),
                "child_ctx_ac": float((S["ph_test_ctx_child"][0] > t).mean()), "child_ctx_aw_near": float((S["ph_test_ctx_child"][1] > t).mean()),
                "adult_so_ac": float((S["ph_test_iso_adult_so"][0] > t).mean()), "adult_so_aw_near": float((S["ph_test_iso_adult_so"][1] > t).mean())}
            if "ph_test_iso_cp" in S: R[f"{mode}@{int(x*100)}"].update({"cp_ac": float((S["ph_test_iso_cp"][0] > t).mean()), "cp_aw_near": float((S["ph_test_iso_cp"][1] > t).mean())})
    # AUC-like: child pairs
    from itertools import product
    c, w = S["ph_test_iso_child"][0], S["ph_test_iso_child"][1]; R["child_auc_near"] = float((c[:, None] > w[None, ::7]).mean())
    c, w = S["T1"], w3; R["T1_T3_auc"] = float((c[:, None] > w[None, :]).mean() + 0.5 * (c[:, None] == w[None, :]).mean())
    return R

# baseline: classifier probability (what v4 did)
def base_fn(F_, L_, k): return torch.softmax(torch.tensor(L_), -1).numpy()[np.arange(len(k)), np.asarray(k)]
out = {"baseline_v4_classifier": evaluate(score_all(base_fn), "v4 classifier p(intended)")}
print("baseline", json.dumps({k: out["baseline_v4_classifier"][k] for k in ("honest@10", "honest@5")}, default=float)[:600], flush=True)
# ---------------- train verifier (seeds averaged)
models = []
for seed in range(a.seeds):
    torch.manual_seed(seed); rng = np.random.default_rng(100 + seed); m_ = Verif().to(dev); opt = torch.optim.AdamW(m_.parameters(), 1e-3, weight_decay=0.02)
    TFd, TLd = TF.to(dev), TL.to(dev); steps = 0
    for ep in range(a.epochs):
        I, K, T, W_ = pairs(rng); perm = rng.permutation(len(I)); m_.train(); tot = 0
        for b in range(0, len(I), 2048):
            j = perm[b:b + 2048]; jj = torch.tensor(I[j], device=dev)
            lo_ = m_(TFd[jj], TLd[jj], torch.tensor(K[j], device=dev)); loss = (F.binary_cross_entropy_with_logits(lo_, torch.tensor(T[j], device=dev), reduction="none") * torch.tensor(W_[j], device=dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        for g in opt.param_groups: g["lr"] *= 0.8
        print(f"seed {seed} epoch {ep} loss {tot / (len(I) / 2048):.4f}", flush=True)
    models.append(m_.eval())
@torch.no_grad()
def ver_fn(F_, L_, k):
    f = torch.tensor(F_, device=dev); l = torch.tensor(L_, device=dev); kk = torch.tensor(np.asarray(k), device=dev)
    return np.mean([torch.sigmoid(m_(f, l, kk)).cpu().numpy() for m_ in models], 0)
out["verifier"] = evaluate(score_all(ver_fn), "v5 verifier")
if a.save: torch.save({"states": [m_.state_dict() for m_ in models], "mu": mu, "sd": sd}, a.save)
json.dump(out, open(a.out, "w"), indent=1, default=float)
for k in ("baseline_v4_classifier", "verifier"):
    R = out[k]; print(k, "AUC T1vsT3 %.3f child near AUC %.3f" % (R["T1_T3_auc"], R["child_auc_near"]))
    for mm in ("honest@10", "honest@5", "tuned@10", "tuned@5"):
        r = R[mm]; print("  ", mm, "T1 ac %.2f (no g002 %.2f) T2 %.2f | T3 aw %.2f %s | child iso ac %.2f aw_near %.2f aw_rand %.2f" % (r["ac_T1"], r["ac_T1_no_g002"], r["ac_T2"], r["aw_T3"], {a_: round(b_, 2) for a_, b_ in r["aw_by_type"].items()}, r["child_iso_ac"], r["child_iso_aw_near"], r["child_iso_aw_rand"]))
