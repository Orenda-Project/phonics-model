"""CTC helpers: forced alignment (Viterbi) and GOP-style scores. numpy only."""
import numpy as np

def ctc_force_align(logp, tokens, blank):
    """logp (T,V) numpy log-probs; tokens list[int]. Returns per-token (first_frame, last_frame) of emission
    and span end (frame before next token's first frame). Standard CTC Viterbi over 2N+1 states."""
    T, V = logp.shape
    N = len(tokens)
    S = 2 * N + 1
    lab = np.full(S, blank, dtype=np.int64)
    lab[1::2] = tokens
    NEG = -1e30
    dp = np.full((T, S), NEG, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int8)
    emit = logp[:, lab]  # (T,S)
    dp[0, 0] = emit[0, 0]
    if S > 1: dp[0, 1] = emit[0, 1]
    allow2 = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        allow2[s] = lab[s] != lab[s - 2]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate(([NEG], prev[:-1]))
        c2 = np.concatenate(([NEG, NEG], prev[:-2]))
        c2 = np.where(allow2, c2, NEG)
        stack = np.stack([c0, c1, c2])
        arg = stack.argmax(0)
        dp[t] = stack[arg, np.arange(S)] + emit[t]
        bp[t] = arg
    # end in last blank or last token
    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] or S == 1 else S - 2
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    first = [None] * N; last = [None] * N
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = s // 2
            if first[k] is None: first[k] = t
            last[k] = t
    return first, last, path

def greedy_decode(logp, blank):
    ids = logp.argmax(1)
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank: out.append(int(i))
        prev = i
    return out

def edit_flags(canon, hyp):
    """Levenshtein align canon tokens (list of tuples of ids) with hyp ids. canon item flagged 1=substituted, 2=deleted.
    Token-level: each canon unit is a tuple of ids; unit OK only if every id matches."""
    flat, owner = [], []
    for i, u in enumerate(canon):
        for tkn in u: flat.append(tkn); owner.append(i)
    n, m = len(flat), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + (flat[i-1] != hyp[j-1]))
    i, j = n, m
    flag = [0] * len(canon)
    while i > 0:
        if j > 0 and D[i, j] == D[i-1, j-1] + (flat[i-1] != hyp[j-1]):
            if flat[i-1] != hyp[j-1]: flag[owner[i-1]] = max(flag[owner[i-1]], 1)
            i -= 1; j -= 1
        elif D[i, j] == D[i-1, j] + 1:
            flag[owner[i-1]] = 2; i -= 1
        else:
            j -= 1
    return flag
