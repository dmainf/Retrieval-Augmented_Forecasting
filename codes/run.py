"""Forecast every query window with a frozen Chronos-2 and save predictions with ground truth.

  --fusion   parallel (examples as covariate rows) or concat (examples spliced in front)
  --select   none, random, ctx, oracle or proposed; see selection.py
  --hide     columns where the query row does not read the example rows (parallel only)

Every setting but --select and --heads defaults to the proposed method, so --select proposed
with the dataset's selection heads (heads.py) is the proposal and the other selections are
compared under the same conditions.

The output table is long: one row per channel, query window and horizon step h, with the
timestamp of that step, the true value and one column per quantile (q0.1 ... q0.9).
evaluate.py turns it into MSE, MAE and QL.

Each channel is saved as soon as it is done (under <name>.parts/), and a run started again with
the same arguments skips the channels already saved. Two processes with the same arguments (for
example --device mps and --device cpu) share the channels between them; whichever finishes the
last channel joins the parts into <name>.parquet.

  python3 codes/run.py                                              # no reference
  python3 codes/run.py --select proposed --heads L12H1,L11H10,L10H12  # the proposed method on ETTh1
  python3 codes/run.py --select proposed --heads L12H1,L11H10,L10H12 --value-score avpre
  python3 codes/run.py --select ctx --fusion concat --top-k 10 --candidates 0
"""
import argparse
import json
import os
import re
import shutil
import time

import numpy as np
import pandas as pd

from chronos2 import Chronos2Rows, concat_context, load_chronos2, parse_heads
from dataset import TimeSeriesData
from selection import (MASKED_NEEDS, VALUE_SCORES, candidates, head_score, masked_score, match,
                       out_projection, precomputed_attention, top_k)

SELECTS = ("none", "random", "ctx", "oracle", "proposed")
# settings an argument can change: the proposed method but for --select; a run is named by the
# ones that differ from these (run_name)
DEFAULTS = {
    "select": "none",
    "fusion": "parallel",
    "top_k": 256,
    "candidates": 2048,
    "hide": "P1",
    # no default: --select proposed needs --heads (per dataset, from heads.py on val)
    "heads": "",
    "head_weights": "precompute",
    "value_score": "none",
    # 512 / 64 as in TS-RAG and Align-RAG; an example's context is as long as the query history
    "history": 512,
    "seq_len": 512,
    "pred_len": 64,
    # every 5th origin: within 0.5% of every origin on ETTh1 val (no reference), a fifth of the cost
    "eval_stride": 5,
    "db_stride": 1,
    "seed": 42,
}
DATASET = "ETTh1"
# an example must end this many points before the forecast origin, fixed so the usable windows
# stay the same when --seq-len changes
GAP = 96
ETT_MONTHS = (12, 4, 4)
TRAIN_FRAC = 0.7
TEST_FRAC = 0.2
MODEL_NAME = "amazon/chronos-2"
# Apple GPU; falls back to CPU where MPS is unavailable
DEVICE = "mps"
# vectors of the train windows, saved per dataset, channel and head (see pool_features)
CACHE_DIR = "./runs/cache"
REPORT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TOKEN_BUDGET = 24576
HISTORY, SEQ_LEN, PRED_LEN = DEFAULTS["history"], DEFAULTS["seq_len"], DEFAULTS["pred_len"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root-path", default="./Datasets/_parquet")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--channels", default="", help="comma-separated; empty = every column")
    p.add_argument("--eval-split", default="val", choices=["val", "test"])
    p.add_argument("--select", choices=SELECTS)
    p.add_argument("--fusion", choices=["parallel", "concat"])
    p.add_argument("--top-k", type=int)
    p.add_argument("--candidates", type=int, help="drawn per query at random; 0 = every usable window")
    p.add_argument("--hide", help="e.g. P1 or P1,C1 (P: forecast patch, C: context patch from the "
                                  "origin back, REG); empty = read everywhere")
    p.add_argument("--heads", help="needed by --select proposed, e.g. L12H1,L11H10,L10H12 (1-based layer "
                                   "and head, as heads.py proposes)")
    p.add_argument("--head-weights", choices=["precompute", "exact"])
    p.add_argument("--value-score", choices=VALUE_SCORES,
                   help="proposed, precompute: score with the candidates run with their future hidden too "
                        "(selection.py); avpre is (E)")
    p.add_argument("--select-only", action="store_true", help="pick the examples without forecasting")
    p.add_argument("--history", type=int, help="query history fed to the model")
    p.add_argument("--seq-len", type=int, help="context length of an example")
    p.add_argument("--pred-len", type=int)
    p.add_argument("--eval-stride", type=int)
    p.add_argument("--db-stride", type=int, help="stride for cutting the train windows")
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default=DEVICE, choices=["mps", "cpu"])
    p.add_argument("--threads", default=0, type=int)
    p.add_argument("--output-dir", default="./runs")
    p.add_argument("--tag", default="", help="appended to the run name")
    p.add_argument("--run-name", default="", help="replaces the run name altogether")
    p.add_argument("--overwrite", action="store_true", help="replace an existing result")
    a = p.parse_args()
    hide_given = a.hide is not None
    for key, value in DEFAULTS.items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    if a.seq_len > a.history:
        p.error("an example's context (--seq-len) cannot be longer than the query history")
    if a.fusion == "concat":
        if hide_given and a.hide:
            p.error("--hide applies to parallel rows only")
        a.hide = ""
    if a.value_score != "none" and (a.select != "proposed" or a.head_weights != "precompute"):
        p.error("--value-score needs --select proposed and --head-weights precompute")
    if a.value_score != "none" and (a.db_stride != 1 or a.candidates == 0):
        p.error(f"--value-score {a.value_score} needs --db-stride 1 and --candidates > 0")
    if a.select == "proposed" and not a.heads:
        p.error("--select proposed needs --heads; take them from heads.py (runs/heads/<dataset>_val_exact.json)")
    if a.select_only and a.select == "none":
        p.error("--select-only needs a --select")
    return a


def run_name(a) -> str:
    """<dataset>_<split>_<method>[_<condition>...]: the method from --select, --fusion and
    --value-score, the conditions only where they differ from DEFAULTS; lower case, "_" between
    fields and "-" inside one. The heads are not in the name (see _args.json)."""
    if a.run_name:
        return a.run_name
    d = DEFAULTS
    method = a.select
    if a.select == "proposed" and a.value_score != "none":
        method = "proposed-e" if a.value_score == "avpre" else "proposed-" + a.value_score.replace("_", "-")
    if a.select != "none" and a.fusion == "concat":
        method = "concat-" + method
    parts = [a.dataset, a.eval_split, method]
    if a.select != "none":
        parts += [f"k{a.top_k}"] if a.top_k != d["top_k"] else []
        parts += ["mall" if a.candidates == 0 else f"m{a.candidates}"] if a.candidates != d["candidates"] else []
        if a.fusion == "parallel" and a.hide != d["hide"]:
            parts.append("hide-" + "-".join(re.sub(r"[^0-9a-z]", "", c.lower()) for c in a.hide.split(","))
                         if a.hide else "nohide")
        parts += ["exact"] if a.select == "proposed" and a.head_weights != d["head_weights"] else []
        parts += [f"sl{a.seq_len}"] if a.seq_len != d["seq_len"] else []
        parts += [f"db{a.db_stride}"] if a.db_stride != d["db_stride"] else []
        parts += [f"s{a.seed}"] if a.seed != d["seed"] else []
    for tag, key in (("pl", "pred_len"), ("h", "history"), ("es", "eval_stride")):
        parts += [f"{tag}{getattr(a, key)}"] if getattr(a, key) != d[key] else []
    parts += ["selonly"] if a.select_only else []
    if a.channels:
        parts.append("ch-" + "-".join(re.sub(r"[^0-9a-z]", "", c.lower()) for c in a.channels.split(",")))
    parts += [re.sub(r"[^0-9a-z-]", "", a.tag.lower())] if a.tag else []
    return "_".join(parts)


def pool_features(a, rows, name, pool, future: bool, heads=(), want=("k",)):
    """Arrays want (q, k, v) of rows.alone_features over the train windows pool, with their true future
    or with it hidden. Saved per head under CACHE_DIR and read back on later runs with the same
    dataset, channel, lengths and --db-stride."""
    tag = (f"{a.dataset}_{re.sub(r'[^0-9A-Za-z]', '', name)}_s{a.seq_len}_p{a.pred_len}_db{a.db_stride}_"
           + ("fut" if future else "mask"))
    paths = lambda x: [os.path.join(CACHE_DIR, f"{tag}_L{h[0] + 1}H{h[1] + 1}_{x}.npy") for h in heads]
    if not all(os.path.exists(f) for x in want for f in paths(x)):
        s = a.seq_len
        got = rows.alone_features(pool[:, :s], pool[:, s:] if future else None, heads, want)
        os.makedirs(CACHE_DIR, exist_ok=True)
        for x, arr in zip(want, got):
            for j, f in enumerate(paths(x)):
                if not os.path.exists(f):
                    np.save(f, arr[:, j])
        return got
    return tuple(np.stack([np.load(f) for f in paths(x)], 1) for x in want)


def select_head(a, rows, heads, history, pool, cand, valid, name):
    """(n, M) scores of the candidates by the group attention of the chosen heads (with
    --value-score, of the candidates run with their future hidden too; see selection.py)."""
    score = np.empty(cand.shape)
    s = a.seq_len
    if a.head_weights == "precompute":
        if a.value_score != "none":
            proj = out_projection(rows.head_out_gram(heads))
            q, k_self, v_self = rows.head_vectors(history, None, heads, values=True)
            need = MASKED_NEEDS[a.value_score]
            vecs = {}
            fut = [x for x in ("q", "k", "v") if x in need]
            mask = [x for x in ("q", "k", "v") if x + "m" in need]
            if fut:
                vecs.update(zip(fut, pool_features(a, rows, name, pool, True, heads, tuple(fut))))
            if mask:
                vecs.update(zip([x + "m" for x in mask], pool_features(a, rows, name, pool, False, heads,
                                                                      tuple(mask))))
            vecs = {x: proj(y) if x.startswith("v") else y for x, y in vecs.items()}
            v_self = proj(v_self)
            for i in range(len(cand)):
                if not valid[i].all():
                    raise ValueError(f"--value-score {a.value_score} needs every candidate valid")
                score[i] = masked_score(a.value_score, q[i], k_self[i], v_self[i], cand[i], vecs)
            return score
        q, k_self = rows.head_vectors(history, None, heads)
        k_pool, = pool_features(a, rows, name, pool, True, heads, ("k",))
        for i in range(len(cand)):
            score[i] = head_score(precomputed_attention(q[i], k_self[i], k_pool, cand[i], valid[i]), valid[i])
        return score
    step = max(1, rows.token_budget // ((history.shape[1] // rows.patch + 1 + rows.n_out)
                                        + cand.shape[1] * rows.s))
    for lo in range(0, len(cand), step):
        sl = slice(lo, lo + step)
        ex = pool[cand[sl]]
        att = rows.head_attention(history[sl], ex[..., :s], ex[..., s:], valid[sl], heads)
        for j, i in enumerate(range(lo, min(lo + step, len(cand)))):
            score[i] = head_score(att[j], valid[i])
    return score


def _claim(lock: str) -> bool:
    """Take the channel for this process unless a live process holds it."""
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(open(lock).read() or 0)
                os.kill(pid, 0)
                return False
            except (ValueError, ProcessLookupError, FileNotFoundError):
                try:
                    os.remove(lock)
                except FileNotFoundError:
                    pass
    return False


def _write(df: pd.DataFrame, path: str):
    tmp = path + ".tmp"
    df.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, path)


def forecast_channel(a, data, rows, ch, name, hide, heads):
    """The predictions and the picked examples of one channel (either may be None)."""
    s = a.seq_len
    query = data.windows(a.eval_split, ch, a.eval_stride)
    win = np.arange(len(query), dtype=np.int64)
    starts = win * a.eval_stride
    history = data.history(a.eval_split, ch, starts, a.history)
    futures = query[:, s:]
    picked = None
    if a.select == "none":
        out = rows.predict(history)
    else:
        pool = data.windows("train", ch, a.db_stride)
        limit = data.past_limit(a.eval_split, starts, a.db_stride, GAP)
        cand, valid = candidates(limit, len(pool), a.candidates, a.seed, name, win)
        if a.select == "random":
            if not valid[:, :a.top_k].all():
                raise ValueError(f"a query has fewer than k={a.top_k} candidates")
            idx, score = cand[:, :a.top_k], np.zeros((len(cand), a.top_k))
        elif a.select == "ctx":
            idx, score = match(history[:, -s:], history[:, -s:], pool[:, :s], pool[:, :s], cand, valid, a.top_k)
        elif a.select == "oracle":
            idx, score = match(futures, history[:, -s:], pool[:, s:], pool[:, :s], cand, valid, a.top_k)
        else:
            idx, score = top_k(select_head(a, rows, heads, history, pool, cand, valid, name), cand, valid, a.top_k)
        ex = pool[idx]
        if a.select_only:
            out = None
        elif a.fusion == "parallel":
            out = rows.predict(history, ex[..., :s], ex[..., s:], hide)
        else:
            out = rows.predict(concat_context(history, ex, rows.patch, rows.context_length))
        picked = pd.DataFrame({"channel": name, "window": np.repeat(win, a.top_k),
                               "rank": np.tile(np.arange(a.top_k), len(query)),
                               "db_index": idx.reshape(-1), "score": score.reshape(-1)})
    if out is None:
        return None, picked
    n, p = len(query), a.pred_len
    dates = data.future_dates(a.eval_split, starts)
    table = pd.DataFrame({"channel": name, "window": np.repeat(win, p), "start": np.repeat(starts, p),
                          "forecast_start": np.repeat(dates[:, 0], p), "h": np.tile(np.arange(p), n),
                          "date": dates.reshape(-1), "true": futures.reshape(-1)})
    for i, q in enumerate(REPORT_QUANTILES):
        table[f"q{q:g}"] = out[:, i].reshape(-1)
    return table, picked


def main():
    a = parse_args()
    stem = os.path.join(a.output_dir, run_name(a))
    done = f"{stem}_selected.parquet" if a.select_only else f"{stem}.parquet"
    parts = f"{stem}.parts"
    if a.overwrite:
        for f in (f"{stem}.parquet", f"{stem}_selected.parquet", f"{stem}_args.json"):
            if os.path.exists(f):
                os.remove(f)
        shutil.rmtree(parts, ignore_errors=True)
    if os.path.exists(done):
        raise SystemExit(f"{done} exists; pass --overwrite or --tag")
    os.makedirs(parts, exist_ok=True)
    data = TimeSeriesData(a.root_path, a.dataset, a.seq_len, a.pred_len, a.channels,
                          ett_months=ETT_MONTHS, train_frac=TRAIN_FRAC, test_frac=TEST_FRAC)
    rows = Chronos2Rows(load_chronos2(MODEL_NAME, a.device, a.threads), a.seq_len, a.pred_len,
                        REPORT_QUANTILES, TOKEN_BUDGET)
    if a.history > rows.context_length:
        raise SystemExit(f"--history {a.history} exceeds the model's {rows.context_length}-point context")
    hide = rows.columns(a.hide)
    heads = parse_heads(a.heads) if a.heads else None
    key = lambda name: os.path.join(parts, re.sub(r"[^0-9A-Za-z]", "", name))
    finished = lambda name: os.path.exists(key(name) + ".json")

    for ch, name in enumerate(data.channels):
        if finished(name) or not _claim(key(name) + ".lock"):
            continue
        t0 = time.time()
        table, picked = forecast_channel(a, data, rows, ch, name, hide, heads)
        if table is not None:
            _write(table, key(name) + ".parquet")
        if picked is not None:
            _write(picked, key(name) + "_selected.parquet")
        n = len(data.windows(a.eval_split, ch, a.eval_stride))
        with open(key(name) + ".json", "w") as f:
            json.dump({"device": rows.device.type, "queries": n, "seconds": round(time.time() - t0, 1)}, f)
        os.remove(key(name) + ".lock")
        print(f"  [{ch + 1}/{data.n_channels}] {name}: {n} queries, {time.time() - t0:.0f} s on "
              f"{rows.device.type}", flush=True)

    if not all(finished(c) for c in data.channels) or not _claim(os.path.join(parts, "join.lock")):
        print(f"channels left to other processes; the last one writes {done}")
        return
    if os.path.exists(done):
        return
    channels = {c: json.load(open(key(c) + ".json")) for c in data.channels}
    if not a.select_only:
        _write(pd.concat([pd.read_parquet(key(c) + ".parquet") for c in data.channels], ignore_index=True),
               f"{stem}.parquet")
    if a.select != "none":
        _write(pd.concat([pd.read_parquet(key(c) + "_selected.parquet") for c in data.channels],
                         ignore_index=True), f"{stem}_selected.parquet")
    args = {k: v for k, v in vars(a).items() if k not in ("overwrite", "device", "threads")}
    with open(f"{stem}_args.json", "w") as f:
        json.dump({**args, "gap": GAP, "ett_months": ETT_MONTHS, "train_frac": TRAIN_FRAC,
                   "test_frac": TEST_FRAC, "model": MODEL_NAME, "quantiles": REPORT_QUANTILES,
                   "channels_used": data.channels, "channel_runs": channels}, f, indent=1)
    shutil.rmtree(parts)
    print(f"saved {done}")


if __name__ == "__main__":
    main()
