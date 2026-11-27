"""How the reference examples are chosen.

Every method picks K examples per query among the same candidates: train windows of the query's
channel that end at least GAP points before the forecast origin, --candidates of them drawn at
random per query (all of them when 0).

random    the first K candidates (the draw is already random)
ctx       z-normalized Euclidean nearest neighbours: the query's last seq_len history points and
          each window's context, both standardized on themselves (match)
oracle    the same with the query's TRUE future against each window's future, both standardized on
          their own context (diagnostic; it reads the answer)
proposed  group attention of chosen heads: per head and forecast column, a softmax of the query's
          query vector over its own key and the candidates' keys; the weights on the candidates are
          averaged over the forecast columns, renormed to sum to 1 and averaged over the heads, and
          the K largest are kept.
            precompute  every row runs on its own, so a candidate's key is fixed and computed once
                        per window (rows do not read each other)
            exact       the query and all its candidates in one forward
          --value-score also runs every candidate with its future hidden (masked_score)
"""
import zlib

import numpy as np


def candidates(limit: np.ndarray, n_pool: int, m: int, seed: int, channel: str, ids=None):
    """(n, M) pool indices drawn per query at random among the windows <= limit[i]
    (all of them when m is 0) and their validity (shorter draws are padded). The draw of
    query i is seeded by ids[i] (default i), its index among all the split's origins."""
    limit = np.minimum(limit, n_pool - 1)
    crc = zlib.crc32(channel.encode())
    draws = []
    ids = np.arange(len(limit)) if ids is None else ids
    for i, lim in zip(ids, limit):
        perm = np.random.default_rng([seed, crc, int(i)]).permutation(int(lim) + 1)
        draws.append(perm if m == 0 else perm[:m])
    width = max(len(d) for d in draws)
    cand = np.zeros((len(limit), width), dtype=np.int64)
    valid = np.zeros((len(limit), width), dtype=bool)
    for i, d in enumerate(draws):
        cand[i, :len(d)], valid[i, :len(d)] = d, True
    return cand, valid


def top_k(score: np.ndarray, cand: np.ndarray, valid: np.ndarray, k: int):
    """Highest-scoring k valid candidates per query -> pool indices and scores (n, k)."""
    if (valid.sum(1) < k).any():
        raise ValueError(f"a query has fewer than k={k} candidates")
    score = np.where(valid, score, -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(cand, order, 1), np.take_along_axis(score, order, 1)


def standardize(x: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    mu = ctx.mean(-1, keepdims=True)
    sd = ctx.std(-1, keepdims=True)
    return (x - mu) / np.maximum(sd, 1e-8)


def match(q: np.ndarray, q_ctx: np.ndarray, w: np.ndarray, w_ctx: np.ndarray, cand, valid, k: int,
          chunk: int = 64, margin: int = 64):
    """K nearest windows by Euclidean distance after each side is standardized on its own context:
    q (n, L) against w (N, L), q_ctx and w_ctx the contexts they are standardized on. Distances to the
    whole pool come from one matrix product per chunk of queries; the nearest k + margin are then
    measured exactly and ordered by (distance, position in the draw), as a stable sort of every
    candidate would order them. A query whose exact k-th distance is not clearly below the rest falls
    back to measuring every candidate exactly. -> pool indices and minus the distances (n, k)."""
    if (valid.sum(1) < k).any():
        raise ValueError(f"a query has fewer than k={k} candidates")
    zq = standardize(q.astype(np.float64), q_ctx.astype(np.float64))
    zw = standardize(w.astype(np.float64), w_ctx.astype(np.float64))
    nw = (zw ** 2).sum(1)
    idx = np.empty((len(q), k), dtype=np.int64)
    score = np.empty((len(q), k))
    for lo in range(0, len(q), chunk):
        d2 = (zq[lo:lo + chunk] ** 2).sum(1)[:, None] + nw[None] - 2 * zq[lo:lo + chunk] @ zw.T
        for i in range(lo, min(lo + chunk, len(q))):
            c, ok = cand[i], valid[i]
            approx = np.where(ok, d2[i - lo, c], np.inf)
            m = min(k + margin, int(ok.sum()))
            pos = np.argpartition(approx, m - 1)[:m] if m < len(c) else np.flatnonzero(ok)
            exact = np.sqrt(((zw[c[pos]] - zq[i]) ** 2).sum(1))
            order = np.lexsort((pos, exact))[:k]
            rest = np.setdiff1d(np.flatnonzero(ok), pos, assume_unique=True)
            tol = 1e-6 * (1.0 + exact.max())
            if len(rest) and exact[order[-1]] ** 2 >= approx[rest].min() - tol:
                pos = np.flatnonzero(ok)
                exact = np.sqrt(((zw[c[pos]] - zq[i]) ** 2).sum(1))
                order = np.lexsort((pos, exact))[:k]
            idx[i], score[i] = c[pos[order]], -exact[order]
    return idx, score


def head_weights(att: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """att (heads, cols, 1 + M) softmax weights over [self, candidates] -> (heads, M): the
    weights on the candidates averaged over the columns and renormed to sum to 1 per head."""
    w = att[..., 1:].mean(1) * valid
    return w / np.maximum(w.sum(-1, keepdims=True), 1e-30)


def head_score(att: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(M,) score of the candidates: head_weights averaged over the heads."""
    return head_weights(att, valid).mean(0)


def precomputed_attention(q: np.ndarray, k_self: np.ndarray, k_pool: np.ndarray,
                          cand: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """q, k_self (heads, cols, d) of one query, k_pool (N, heads, cols, d) ->
    (heads, cols, 1 + M) softmax over its own key and its candidates' keys."""
    logit = np.einsum("hcd,mhcd->hcm", q, k_pool[cand])
    logit = np.where(valid[None, None], logit, -np.inf)
    full = np.concatenate([(q * k_self).sum(-1)[..., None], logit], -1)
    full = np.exp(full - full.max(-1, keepdims=True))
    return full / full.sum(-1, keepdims=True)


VALUE_SCORES = ("none", "q", "qpre", "qchange", "qchange_s", "k", "kpre", "kchange", "kchange_s", "v", "vpre",
                "vchange", "vchange_s", "qkpre", "qkchange", "qkv", "qkvpre", "qkvchange", "avpre", "avchpre")


def out_projection(gram: np.ndarray):
    """Map values (..., heads, cols, d) by the Cholesky factor of each head's W_O^T W_O (gram), so
    that plain dot products of the mapped values are those of the heads' outputs v W_O."""
    g = gram.astype(np.float64)
    ch = np.stack([np.linalg.cholesky(x + 1e-9 * np.trace(x) / len(x) * np.eye(len(x))) for x in g])
    return lambda v: np.einsum("...hcd,hde->...hce", v.astype(np.float64), ch).astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def candidate_terms(q0: np.ndarray, k0: np.ndarray, v0: np.ndarray, X: dict) -> dict:
    """The terms of one query's candidates, each (heads, cols, M). q0, k0, v0 (heads, cols, d) are the
    query's (its future hidden), X holds the candidates' vectors (M, heads, cols, d): q, k, v with their
    true future and qm, km, vm with it hidden (values mapped by out_projection), any subset of them.
      self        q0 k0, (heads, cols, 1)
      qk, qkpre   q0 k_j, q0 km_j
      qkchange    q0 (k_j - km_j)
      x           |x_j - x0|      x in q, k, v
      xpre        |xm_j - x0|
      xchange     |x_j - xm_j|"""
    t = {"self": (q0 * k0).sum(-1)[..., None].astype(np.float64)}
    norm = lambda a, b: np.sqrt(((a.astype(np.float64) - b) ** 2).sum(-1)).transpose(1, 2, 0)
    for x, x0 in (("q", q0), ("k", k0), ("v", v0)):
        x0 = x0.astype(np.float64)[None]
        if x in X:
            t[x] = norm(X[x], x0)
        if x + "m" in X:
            t[x + "pre"] = norm(X[x + "m"], x0)
        if x in X and x + "m" in X:
            t[x + "change"] = norm(X[x], X[x + "m"])
    logit = lambda k: np.einsum("hcd,mhcd->hcm", q0, k).astype(np.float64)
    if "k" in X:
        t["qk"] = logit(X["k"])
    if "km" in X:
        t["qkpre"] = logit(X["km"])
    if "k" in X and "km" in X:
        t["qkchange"] = logit(X["k"] - X["km"])
    return t


TERM_NEEDS = {"qk": ("k",), "q": ("q",), "qpre": ("qm",), "qchange": ("q", "qm"), "k": ("k",), "kpre": ("km",),
              "kchange": ("k", "km"), "v": ("v",), "vpre": ("vm",), "vchange": ("v", "vm"), "qkpre": ("km",),
              "qkchange": ("k", "km"), "qkv": ("k", "v"), "qkvpre": ("km", "vm"), "qkvchange": ("k", "v", "vm"),
              "avpre": ("k", "vm"), "avchpre": ("k", "v", "vm")}
MASKED_NEEDS = {k: TERM_NEEDS[k.removesuffix("_s")] for k in VALUE_SCORES if k != "none"}
_SMALL_FIRST = ("q", "qpre", "k", "kpre", "vpre")


def _weights(logit: np.ndarray, own: np.ndarray) -> np.ndarray:
    """softmax over [own, candidates] per head and column -> the weights on the candidates (heads, cols, M)."""
    return _softmax(np.concatenate([own, logit], -1))[..., 1:]


def _renorm(w: np.ndarray) -> np.ndarray:
    w = w.mean(1)
    return w / w.sum(-1, keepdims=True)


def head_terms(kind: str, t: dict) -> np.ndarray:
    """(heads, M) score of the candidates per head from candidate_terms t, larger first.
      qk          softmax of q0 k_j (with the query's own q0 k0), averaged over the columns and renormed to sum
                  to 1 (head_weights); the proposed method
      x, xpre     minus |x_j - x0|, |xm_j - x0| summed over the columns (x in q, k); v: plus |v_j - v0|
                  (how far the head's output moves), vpre: minus |vm_j - v0|
      xchange     |x_j - xm_j| summed over the columns, larger first (x in q, k, v); xchange_s smaller first
      qkpre       as qk from q0 km_j (with q0 k0)
      qkchange    as qk from q0 (k_j - km_j) (the query's own logit taken as 0)
      qkv         sum over the columns of softmax(q0 k_j) |v_j - v0|
      qkvpre      sum over the columns of softmax(q0 km_j) |vm_j - v0|
      qkvchange   sum over the columns of softmax(q0 k_j) |v_j - vm_j|
      avpre       qk / the sum of |vm_j - v0| over the columns
      avchpre     qk times the sum of |v_j - vm_j| over the columns / the sum of |vm_j - v0|"""
    if kind.endswith("_s"):
        return -head_terms(kind[:-2], t)
    if kind in ("q", "qpre", "qchange", "k", "kpre", "kchange", "v", "vpre", "vchange"):
        return (-1 if kind in _SMALL_FIRST else 1) * t[kind].sum(1)
    if kind == "qk":
        return _renorm(_weights(t["qk"], t["self"]))
    if kind == "qkpre":
        return _renorm(_weights(t["qkpre"], t["self"]))
    if kind == "qkchange":
        return _renorm(_weights(t["qkchange"], np.zeros_like(t["self"])))
    if kind == "qkv":
        return (_weights(t["qk"], t["self"]) * t["v"]).sum(1)
    if kind == "qkvpre":
        return (_weights(t["qkpre"], t["self"]) * t["vpre"]).sum(1)
    if kind == "qkvchange":
        return (_weights(t["qk"], t["self"]) * t["vchange"]).sum(1)
    if kind == "avpre":
        return head_terms("qk", t) / np.maximum(t["vpre"].sum(1), 1e-30)
    if kind == "avchpre":
        return head_terms("qk", t) * t["vchange"].sum(1) / np.maximum(t["vpre"].sum(1), 1e-30)
    raise ValueError(kind)


def masked_score(kind: str, q: np.ndarray, k_self: np.ndarray, v_self: np.ndarray, cand: np.ndarray,
                 vecs: dict) -> np.ndarray:
    """(M,) score of one query's candidates cand (pool indices, all valid): head_terms averaged over the
    heads (avpre, avchpre: the heads' mean qk times / over the distances summed over the heads). q, k_self,
    v_self (heads, cols, d) are the query's, vecs the arrays of every pool window (N, heads, cols, d) named
    as in candidate_terms."""
    X = {x: vecs[x][cand] for x in MASKED_NEEDS[kind]}
    t = candidate_terms(q, k_self, v_self, X)
    if kind == "avpre":
        return head_terms("qk", t).mean(0) / np.maximum(t["vpre"].sum((0, 1)), 1e-30)
    if kind == "avchpre":
        return head_terms("qk", t).mean(0) * t["vchange"].sum((0, 1)) / np.maximum(t["vpre"].sum((0, 1)), 1e-30)
    return head_terms(kind, t).mean(0)
