"""v5: shared verification evaluation on stored features (dict-like Z with keys 'E_T1__F', ...). Used by verifier.py-style scoring and by the tiny students."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from evalsets import NEAR_KEYS, near_of, wthr, boot
class Evaluator:
    def __init__(self, Z, near):
        self.Z = Z; self.near = near
        get = self.get = lambda n, k: Z[f"{n}__{k}"]
        def E(n): return get("E_" + n, "F").astype(np.float32), get("E_" + n, "L").astype(np.float32)
        sets = {}
        for n in ["T1", "T2", "T2conv", "T3neg", "VALreal", "VALneg"]: sets[n] = E(n) + (get("E_" + n, "y"),)
        phs = {n: E(n) + (get("E_" + n, "y"),) for n in ["val_iso", "test_iso_all", "test_ctx_all", "test_iso_child", "test_ctx_child", "test_iso_adult_so", "test_iso_cp"] if f"E_{n}__F" in Z.files}
        ids = {n: list(get("E_" + n, "ids")) for n in ["T1", "T2", "VALreal"]}
        voice_T1 = get("E_T1", "voice")
        rng_e = np.random.default_rng(11)
        partner = {n: np.array([S2I[near_of(SIDS[y], rng_e)] for y in v[2]]) for n, v in phs.items()}
        partner_rand = {n: (v[2] + 1 + rng_e.integers(0, 46, len(v[2]))) % 47 for n, v in phs.items()}


        self.sets, self.phs, self.ids, self.voice_T1, self.partner, self.partner_rand = sets, phs, ids, voice_T1, partner, partner_rand
    def score_all(self, fn):
        sets, phs, ids, near, get, partner, partner_rand = self.sets, self.phs, self.ids, self.near, self.get, self.partner, self.partner_rand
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


    def evaluate(self, S, tag):
        voice_T1 = self.voice_T1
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


