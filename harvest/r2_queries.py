"""Round 2 search queries: per set and per sound. Weak sounds (Kamal's ear, 18) get more templates.
usage: python r2_queries.py  -> prints JSON lines {q, sid, kind, weak}"""
import json
WEAK = ["cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "digraph-th-voiced", "cons-v", "cons-z", "digraph-zh", "cons-h",
        "stop-p", "stop-ck", "stop-g", "cons-w", "cons-l", "cons-r", "digraph-ng", "extra-qu", "r-air"]
NAMES = {
 "stop-p": ["p", "puh"], "stop-b": ["b", "buh"], "stop-t": ["t", "tuh"], "stop-d": ["d", "duh"], "stop-ck": ["k", "c as in cat", "ck"],
 "stop-g": ["g", "guh"], "stop-j": ["j", "juh"], "digraph-ch": ["ch"], "cons-w": ["w", "wh"], "cons-y": ["y", "yuh"], "extra-qu": ["qu", "kw"],
 "extra-x": ["x", "ks"], "cons-f": ["f", "ff", "fff"], "cons-s": ["s", "ss", "sss"], "digraph-sh": ["sh", "shh"],
 "digraph-th-quiet": ["th unvoiced", "th as in thin", "th quiet"], "cons-v": ["v", "vvv"], "cons-z": ["z", "zzz"],
 "digraph-th-voiced": ["th voiced", "th as in this", "th as in feather"], "digraph-zh": ["zh", "s as in treasure", "measure"],
 "cons-h": ["h", "hh"], "cons-m": ["m", "mmm"], "cons-n": ["n", "nnn"], "digraph-ng": ["ng", "ng as in ring"], "cons-l": ["l", "lll"],
 "cons-r": ["r", "rrr"], "short-a": ["short a", "a as in apple"], "short-e": ["short e", "e as in egg"], "short-i": ["short i", "i as in igloo"],
 "short-o": ["short o", "o as in octopus"], "short-u": ["short u", "u as in umbrella"], "short-oo": ["short oo", "oo as in book"],
 "long-a": ["ai", "long a", "ay"], "long-e": ["ee", "long e"], "long-i": ["igh", "long i"], "long-o": ["oa", "long o"], "long-oo": ["long oo", "oo as in moon"],
 "aw-au": ["aw", "au"], "oi-oy": ["oi", "oy"], "ow-ou": ["ow", "ou"], "r-ar": ["ar"], "r-or": ["or"], "r-er": ["er", "ur", "ir"],
 "r-ear": ["ear"], "r-air": ["air", "are"], "schwa": ["schwa"], "r-ure": ["ure"]}
SETS = [  # (query, kind)
 "44 phonemes of English", "44 sounds of English phonics", "English phonemes pure sounds", "pure sounds phonics teacher",
 "pure sounds phonics how to say", "how to say the sounds of English pure sounds", "letter sounds pronunciation", "letter sounds phonics teacher",
 "phonics sounds of the alphabet teacher", "alphabet sounds a to z phonics pure", "Jolly Phonics pure sounds", "Jolly Phonics letter sounds actions",
 "Read Write Inc pure sounds", "Read Write Inc speed sounds set 1", "Read Write Inc speed sounds set 2", "Read Write Inc speed sounds set 3",
 "satpin sounds", "s a t p i n phonics sounds", "phonics phase 2 sounds pronunciation", "phonics phase 3 digraphs sounds pronunciation",
 "Letters and Sounds phase 2 pure sounds", "teacher modelling pure sounds", "phonics consonant sounds pronunciation", "phonics vowel sounds pronunciation",
 "phonics digraph sounds", "phonics for parents how to pronounce sounds", "how to teach phonics pure sounds no uh", "how to pronounce phonics sounds correctly",
 "American phonics sounds letter sounds teacher", "British phonics sounds letter sounds teacher", "phonics sounds chart 44", "IPA English sounds consonants vowels pronunciation",
 "English vowel sounds IPA chart", "English consonant sounds IPA chart", "voiced and unvoiced sounds phonics", "mouth positions English sounds",
 "speech therapy articulation sounds isolation", "sounds of English for ESL learners phonemic chart", "phonemic chart English pronunciation", "phoneme isolation phonics",
 "continuous sounds stop sounds phonics", "phonics sounds song teacher voice", "Sound Cards phonics teacher says each sound", "sound wall phonics sounds teacher",
]
TEMPL_ALL = ["{x} sound phonics pure sound", "how to pronounce the {x} sound phonics"]
TEMPL_WEAK = ["/{x}/ sound pronunciation English teacher", "{x} sound isolation phonics teacher", "letter sound {x} pronunciation how to say"]
def queries():
    out = [dict(q=q, sid=None, kind="set", weak=False) for q in SETS]
    for sid, names in NAMES.items():
        weak = sid in WEAK
        for x in names:
            tp = TEMPL_ALL + (TEMPL_WEAK if weak else [])
            if not weak and len(names) > 1 and x != names[0]: tp = TEMPL_ALL[:1]
            for t in tp: out.append(dict(q=t.format(x=x), sid=sid, kind="sound", weak=weak))
    seen, res = set(), []
    for o in out:
        if o["q"] not in seen: seen.add(o["q"]); res.append(o)
    return res
if __name__ == "__main__":
    qs = queries(); print(len(qs), "queries")
    for o in qs: print(json.dumps(o))
