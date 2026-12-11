"""Shared quality-filter rules for round2/voices (used by pilot_summary.py and decide.py). Thresholds are written here and in RESULTS.md."""
import numpy as np
VOICED_SIDS = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}
UNVOICED_FRIC = {"cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h"}
STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch", "extra-qu", "extra-x"}
SONOR = {"cons-m", "cons-n", "digraph-ng", "cons-l", "cons-r", "cons-w", "cons-y"}
def klass(sid):
    if sid in VOICED_SIDS: return "voiced_fricative"
    if sid in UNVOICED_FRIC: return "unvoiced_fricative"
    if sid in STOPS: return "stop"
    if sid in SONOR: return "sonorant"
    return "vowel"
# HNR (noise) check applies where the sound is mostly voiced in the source
HNR_MIN = 6.0; HNR_DROP = 8.0; CONTENT_MAX = 0.85; ENV_MIN = 0.6
def reasons(r, src_voiced=None):
    """list of reject reasons for one qf record (empty = pass)"""
    why = [f for f in r["flags"]]
    if r["env_corr"] < ENV_MIN: why.append("envelope_mismatch")
    if r["content_ratio"] > CONTENT_MAX: why.append("content_drift")
    if r["drift"]["voiced_src"] >= 0.5 and r["cos_tgt"] - r["cos_src"] < -0.05: why.append("speaker_not_changed")   # x-vector is uninformative on hiss/bursts, so voiced clips only
    k = klass(r["sid"]); vsrc = r["drift"]["voiced_src"]
    if (k in ("vowel", "sonorant", "voiced_fricative") or (k == "stop" and vsrc >= 0.5)) and r["hnr_conv"] is not None:
        hs = r["hnr_src"] if r["hnr_src"] is not None else 99
        if r["hnr_conv"] < HNR_MIN or r["hnr_conv"] < hs - HNR_DROP: why.append("noisy")
    return why
