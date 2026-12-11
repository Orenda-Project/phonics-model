"""sid -> recogniser tokens and CMUdict ARPAbet phoneme (shared by labelling steps). IPA chapter/symbol -> sid too."""
SID = {
 "stop-p": (["p"], ["P"]), "stop-b": (["b"], ["B"]), "stop-t": (["t"], ["T"]), "stop-d": (["d"], ["D"]),
 "stop-ck": (["k"], ["K"]), "stop-g": (["ɡ"], ["G"]), "stop-j": (["dʒ"], ["JH"]), "digraph-ch": (["tʃ"], ["CH"]),
 "cons-w": (["w"], ["W"]), "cons-y": (["j"], ["Y"]), "extra-qu": (["k", "w"], ["K", "W"]), "extra-x": (["k", "s"], ["K", "S"]),
 "cons-f": (["f"], ["F"]), "cons-s": (["s"], ["S"]), "digraph-sh": (["ʃ"], ["SH"]), "digraph-th-quiet": (["θ"], ["TH"]),
 "cons-v": (["v"], ["V"]), "cons-z": (["z"], ["Z"]), "digraph-th-voiced": (["ð"], ["DH"]), "digraph-zh": (["ʒ"], ["ZH"]),
 "cons-h": (["h"], ["HH"]), "cons-m": (["m"], ["M"]), "cons-n": (["n"], ["N"]), "digraph-ng": (["ŋ"], ["NG"]),
 "cons-l": (["l", "əl"], ["L"]), "cons-r": (["ɹ"], ["R"]),
 "short-a": (["æ"], ["AE"]), "short-e": (["e", "ɛ"], ["EH"]), "short-i": (["ɪ", "ᵻ"], ["IH"]), "short-o": (["ɒ", "ɑ"], ["AA"]),
 "short-u": (["ʌ"], ["AH"]), "short-oo": (["ʊ"], ["UH"]),
 "long-a": (["eɪ"], ["EY"]), "long-e": (["iː", "i"], ["IY"]), "long-i": (["aɪ"], ["AY"]), "long-o": (["əʊ", "oʊ"], ["OW"]),
 "long-oo": (["uː", "u"], ["UW"]), "aw-au": (["ɔː", "ɔ"], ["AO"]), "oi-oy": (["ɔɪ"], ["OY"]), "ow-ou": (["aʊ"], ["AW"]),
 "r-ar": (["ɑː", "ɑːɹ"], ["AA", "R"]), "r-or": (["ɔː", "ɔːɹ"], ["AO", "R"]), "r-er": (["ɜː", "ɜ", "ɚ"], ["ER"]),
 "r-ear": (["ɪə", "ɪɹ"], ["IH", "R"]), "r-air": (["eə", "ɛɹ"], ["EH", "R"]), "schwa": (["ə"], ["AH"]), "r-ure": (["ʊə", "ʊɹ"], ["UH", "R"]),
}
IPA2SID = {"p": "stop-p", "b": "stop-b", "t": "stop-t", "d": "stop-d", "k": "stop-ck", "ɡ": "stop-g", "g": "stop-g", "dʒ": "stop-j",
 "tʃ": "digraph-ch", "w": "cons-w", "j": "cons-y", "f": "cons-f", "s": "cons-s", "ʃ": "digraph-sh", "θ": "digraph-th-quiet",
 "v": "cons-v", "z": "cons-z", "ð": "digraph-th-voiced", "ʒ": "digraph-zh", "h": "cons-h", "m": "cons-m", "n": "cons-n",
 "ŋ": "digraph-ng", "l": "cons-l", "r": "cons-r", "ɹ": "cons-r", "æ": "short-a", "e": "short-e", "ɛ": "short-e", "ɪ": "short-i",
 "ɒ": "short-o", "ʌ": "short-u", "ʊ": "short-oo", "eɪ": "long-a", "iː": "long-e", "aɪ": "long-i", "əʊ": "long-o", "oʊ": "long-o",
 "uː": "long-oo", "ɔː": "aw-au", "ɔɪ": "oi-oy", "aʊ": "ow-ou", "ɑː": "r-ar", "ɜː": "r-er", "ɪə": "r-ear", "eə": "r-air", "ə": "schwa", "ʊə": "r-ure"}
def dec_has(dec, sid):
    """recogniser cue: the greedy decoded phone string (list of [token, posterior]) contains the sid's tokens (in order for 2-token sids)."""
    toks = [d[0] for d in dec]
    if sid in ("extra-qu", "extra-x", "r-ar", "r-or", "r-ear", "r-air", "r-ure"):
        pass
    alts = SID[sid][0]
    if sid in ("extra-qu", "extra-x"):
        return any(toks[i:i + 2] == alts for i in range(len(toks)))
    return any(t in alts for t in toks)
_c = None
def arpa(word):
    global _c
    if _c is None:
        import cmudict; _c = cmudict.dict()
    p = _c.get(word.strip(".,!?;:'\" ").lower())
    return [x.rstrip("012") for x in p[0]] if p else None
def word_has(word, sid):
    a = arpa(word)
    if not a: return False
    t = SID[sid][1]
    if sid == "schwa": return False  # unstressed vowel, cmudict AH0 is not distinguishable here
    return any(a[i:i + len(t)] == t for i in range(len(a)))
