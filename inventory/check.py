"""Sanity check for inventory/*.tsv. Run: python inventory/check.py"""
import csv, os
here = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: list(csv.DictReader(open(os.path.join(here, f), encoding="utf-8"), delimiter="\t"))
en, sy = rd("en.tsv"), rd("symbols.tsv")
ids = [r["sid"] for r in en]
assert len(ids) == len(set(ids)), "duplicate sound id"
sym_ids = [r["id"] for r in sy]
assert len(sym_ids) == len(set(sym_ids)), "duplicate symbol id"
known = {r["ipa"] for r in sy}
for r in en:
    for k in ("ipa_uk", "ipa_us"):
        assert r[k] in known, f"{r['sid']}: {r[k]} not in symbols.tsv"
    assert r["gate_band_s"], f"{r['sid']}: class {r['class']} has no length band"
print(f"ok: {len(en)} sounds, {len(sy)} symbols, classes: {sorted({r['class'] for r in en})}")
