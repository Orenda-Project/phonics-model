# Speaker r9b ear review (owner), 2026-12-15

Page: private listening page built from `spk-r9b` (reference first, A = j9pub_x4, B = j9pub). Voice Alice, public-tier models.
A and B got the same verdict and the same fault on every one of the 47 sounds: the overnight extensions made no audible difference.

- Correct (29): b, t, d, j, ch, y, x, m, n, short a e i o u oo, long a e i o oo, aw, oi, ow, ar, or, er, ear, schwa, ure.
- Wrong (18): p, ck, g (wrong sound), w, qu (wrong sound), f, s, sh, quiet th, v, z, voiced th, zh, h (too short), ng, l, r (also background noise), air (wrong sound).
- "Robotic" was ticked on 30 sounds, including most of the correct ones. Background noise: r, short a, long oo.

Reading:
- Ear says 29 of 47 correct (62%); the machine verifier said about 0.17-0.20 "ok" for the same models. The verifier under-counts badly on this model and must be re-calibrated against this review before it is used to pick checkpoints again.
- Every vowel-like sound is right; every noise-like sound (f s sh th v z zh h) is wrong, plus p, k, g, w, l, r, ng, qu, air.
