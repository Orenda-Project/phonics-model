"""Phone-ise the NN child clips (critic round 2, flaw 1): fixed gate-3 chain, 3 per-clip-seed draws, pad to 2 s. Labels copied from the clean-source label (same clip).  python -I build_g3nnph.py"""
import os, sys, pickle, hashlib, numpy as np
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; sys.path.insert(0, V9 + "/scripts"); sys.dont_write_bytecode = True
import build_av as B
rows = pickle.load(open(V9 + "/g3/g3nn_rows.pkl", "rb")); out = []; tsv = open(V9 + "/g3/G3NNP_LABELS.tsv", "w"); tsv.write("gid\tpart\tstratum\tsrc_id\tspk\tsound\tsrc_phones\tsrc_label\tph_phones\tph_label\tmd5_draw0\n")
for r in rows:
    ws = [B.phonise(r["waves"][0], np.random.default_rng(int(hashlib.md5(f"{r['gid']}|{d}".encode()).hexdigest()[:8], 16)), fixed=True, pad_to=2.0) for d in range(3)]
    gid = "g3p_" + r["gid"][3:]; m0 = hashlib.md5(ws[0].tobytes() + str(r["ask"]).encode()).hexdigest()
    out.append(dict(r, gid=gid, part="NNP", stratum="nn_ph", waves=ws, md5=m0)); tsv.write("\t".join([gid, "NNP", "nn_ph", r["src_id"], r["spk"], r["sound"], "", r["src_label"], "", r["src_label"], m0]) + "\n")
pickle.dump(out, open(V9 + "/g3/g3nnph_rows.pkl", "wb")); print(len(out))
