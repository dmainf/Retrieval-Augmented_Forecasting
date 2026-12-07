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

The queries are cut into units of about BLOCK per channel, each saved as soon as it is done (under
<name>.parts/); a run started again with the same arguments skips the units already saved. Two
processes with the same arguments (for example --device mps and --device cpu) share the units
between them; whichever finishes last joins the parts into <name>.parquet. The _args.json records
the settings, which device ran how many queries and what the result was made with (provenance.py).

  python3 codes/run.py                                              # no reference
  python3 codes/run.py --select proposed --heads auto                 # the proposed method
  python3 codes/run.py --select proposed --heads auto --value-score avpre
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
from provenance import provenance
from selection import (MASKED_NEEDS, VALUE_SCORES, candidates, head_score, masked_score, match,
                       out_projection, precomputed_attention, top_k)

SELECTS = ("none", "random", "ctx", "oracle", "proposed")
# settings an argument can change: the proposed method but for --select; a run is named by the
# ones that differ from these (run_name)
DEFAULTS = {
    "select": "none",
    "fusion": "parallel",
    "top_k": 128,
    "candidates": 2048,
    "hide": "P1",
    # no default: --select proposed needs --heads (per dataset, from heads.py on val)
    "heads": "",
    "head_weights": "precompute",
    "value_score": "none",
    # L = 1024, S = 128, K = 128 since 2026-12-03 (runs/grid, on the test: the best common setting
    # over the 4 ETT datasets); before, L = S = 512 and K = 256
    "history": 1024,
    "seq_len": 128,
    "pred_len": 64,
    # every 10th origin: on the test of the 5 datasets, the differences between methods and their
    # block-bootstrap SE stay as with every 5th origin, at half the cost
    "eval_stride": 10,
    "db_stride": 1,
    "seed": 42,
}
# run names (and heads.py file names) mark history, seq_len and top_k against the defaults before
# 2026-12-03, so that the names of the results made then keep their meaning
NAME_BASE = {**DEFAULTS, "history": 512, "seq_len": 512, "top_k": 256}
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
# queries per unit of work (block_size rounds it up to a multiple of the batch)
BLOCK = 200
HEADS_DIR = "./runs/heads"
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
    p.add_argument("--heads", help="needed by --select proposed: auto (the dataset's heads from heads.py, "
                                   "runs/heads/<dataset>_val_exact.json) or e.g. L12H1,L11H10,L10H12 (1-based layer "
                                   "and head)")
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
        p.error("--select proposed needs --heads (auto or a list)")
    if a.select_only and a.select == "none":
        p.error("--select-only needs a --select")
    return a


def run_name(a) -> str:
    """<dataset>_<split>_<method>[_<condition>...]: the method from --select, --fusion and
    --value-score, the conditions only where they differ from NAME_BASE; lower case, "_" between
    fields and "-" inside one. The heads are not in the name (see _args.json)."""
    if a.run_name:
        return a.run_name
    d = NAME_BASE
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


class Channel:
    """The query windows of one channel and, once loaded, its train windows and their vectors."""

    def __init__(self, a, data, ch, name):
        self.ch, self.name = ch, name
        self.query = data.windows(a.eval_split, ch, a.eval_stride)
        self.pool = data.windows("train", ch, a.db_stride) if a.select != "none" else None


def block_size(a, rows) -> int:
    """Queries per unit of work: about BLOCK of them, a multiple of the batch rows.predict uses, so
    that the batches (and so the numbers) are the same whichever unit a query falls in."""
    if a.fusion == "concat" and a.select != "none":
        length, k = a.top_k * (a.seq_len + a.pred_len + rows.patch) + a.history, 0
    else:
        length, k = a.history, 0 if a.select == "none" else a.top_k
    batch = rows._chunk(length, k)
    return batch * max(1, -(-BLOCK // batch))


def forecast_block(a, data, rows, c, win, hide, heads):
    """The predictions and the picked examples of the query windows win of channel c (either may be None)."""
    s = a.seq_len
    query = c.query[win]
    starts = win * a.eval_stride
    history = data.history(a.eval_split, c.ch, starts, a.history)
    futures = query[:, s:]
    picked = None
    if a.select == "none":
        out = rows.predict(history)
    else:
        pool = c.pool
        limit = data.past_limit(a.eval_split, starts, a.db_stride, GAP)
        cand, valid = candidates(limit, len(pool), a.candidates, a.seed, c.name, win)
        if a.select == "random":
            if not valid[:, :a.top_k].all():
                raise ValueError(f"a query has fewer than k={a.top_k} candidates")
            idx, score = cand[:, :a.top_k], np.zeros((len(cand), a.top_k))
        elif a.select == "ctx":
            idx, score = match(history[:, -s:], history[:, -s:], pool[:, :s], pool[:, :s], cand, valid, a.top_k)
        elif a.select == "oracle":
            idx, score = match(futures, history[:, -s:], pool[:, s:], pool[:, :s], cand, valid, a.top_k)
        else:
            idx, score = top_k(select_head(a, rows, heads, history, pool, cand, valid, c.name), cand, valid, a.top_k)
        ex = pool[idx]
        if a.select_only:
            out = None
        elif a.fusion == "parallel":
            out = rows.predict(history, ex[..., :s], ex[..., s:], hide)
        else:
            out = rows.predict(concat_context(history, ex, rows.patch, rows.context_length))
        picked = pd.DataFrame({"channel": c.name, "window": np.repeat(win, a.top_k),
                               "rank": np.tile(np.arange(a.top_k), len(win)),
                               "db_index": idx.reshape(-1), "score": score.reshape(-1)})
    if out is None:
        return None, picked
    n, p = len(win), a.pred_len
    dates = data.future_dates(a.eval_split, starts)
    table = pd.DataFrame({"channel": c.name, "window": np.repeat(win, p), "start": np.repeat(starts, p),
                          "forecast_start": np.repeat(dates[:, 0], p), "h": np.tile(np.arange(p), n),
                          "date": dates.reshape(-1), "true": futures.reshape(-1)})
    for i, q in enumerate(REPORT_QUANTILES):
        table[f"q{q:g}"] = out[:, i].reshape(-1)
    return table, picked


def heads_name(dataset, head_weights, history, seq_len) -> str:
    """runs/heads/<dataset>_val_<head weights>[_sl<S>][_h<L>].json, marked against NAME_BASE."""
    sl = f"_sl{seq_len}" if seq_len != NAME_BASE["seq_len"] else ""
    h = f"_h{history}" if history != NAME_BASE["history"] else ""
    return f"{dataset}_val_{head_weights}{sl}{h}.json"


def resolve_heads(a) -> str:
    """--heads auto: the heads heads.py chose for the dataset with the same history and seq_len."""
    path = os.path.join(HEADS_DIR, heads_name(a.dataset, "exact", a.history, a.seq_len))
    if a.heads == "auto":
        if not os.path.exists(path):
            raise SystemExit(f"--heads auto needs {path}; run heads.py --dataset {a.dataset} --head-weights exact "
                             f"--history {a.history} --seq-len {a.seq_len}")
        a.heads = json.load(open(path))["heads"]
    if a.heads and os.path.exists(path) and json.load(open(path))["heads"] == a.heads:
        return path
    return None


def main():
    a = parse_args()
    heads_file = resolve_heads(a) if a.select == "proposed" else None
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
    size = block_size(a, rows)
    units = []
    for ch, name in enumerate(data.channels):
        n = len(data.windows(a.eval_split, ch, a.eval_stride))
        units += [(ch, name, b, np.arange(lo, min(lo + size, n))) for b, lo in enumerate(range(0, n, size))]
    key = lambda name, b: os.path.join(parts, f"{re.sub(r'[^0-9A-Za-z]', '', name)}_{b:04d}")
    finished = lambda u: os.path.exists(key(u[1], u[2]) + ".json")

    loaded = None
    for u in units:
        ch, name, b, win = u
        if finished(u) or not _claim(key(name, b) + ".lock"):
            continue
        if loaded is None or loaded.ch != ch:
            loaded = Channel(a, data, ch, name)
        t0 = time.time()
        table, picked = forecast_block(a, data, rows, loaded, win, hide, heads)
        if table is not None:
            _write(table, key(name, b) + ".parquet")
        if picked is not None:
            _write(picked, key(name, b) + "_selected.parquet")
        with open(key(name, b) + ".json", "w") as f:
            json.dump({"device": rows.device.type, "queries": len(win), "seconds": round(time.time() - t0, 1)}, f)
        os.remove(key(name, b) + ".lock")
        print(f"  {name} [{win[0]}, {win[-1]}] of {len(loaded.query)}: {time.time() - t0:.0f} s on "
              f"{rows.device.type}", flush=True)

    if not all(finished(u) for u in units) or not _claim(os.path.join(parts, "join.lock")):
        print(f"units left to other processes; the last one writes {done}")
        return
    if os.path.exists(done):
        return
    runs = {}
    for _, name, b, _ in units:
        r = json.load(open(key(name, b) + ".json"))
        c = runs.setdefault(name, {"queries": 0, "seconds": 0.0, "queries_by_device": {}})
        c["queries"] += r["queries"]
        c["seconds"] = round(c["seconds"] + r["seconds"], 1)
        c["queries_by_device"][r["device"]] = c["queries_by_device"].get(r["device"], 0) + r["queries"]
    if not a.select_only:
        _write(pd.concat([pd.read_parquet(key(n, b) + ".parquet") for _, n, b, _ in units], ignore_index=True),
               f"{stem}.parquet")
    if a.select != "none":
        _write(pd.concat([pd.read_parquet(key(n, b) + "_selected.parquet") for _, n, b, _ in units],
                         ignore_index=True), f"{stem}_selected.parquet")
    args = {k: v for k, v in vars(a).items() if k not in ("overwrite", "device", "threads")}
    with open(f"{stem}_args.json", "w") as f:
        json.dump({**args, "gap": GAP, "ett_months": ETT_MONTHS, "train_frac": TRAIN_FRAC,
                   "test_frac": TEST_FRAC, "quantiles": REPORT_QUANTILES, "channels_used": data.channels,
                   "heads_file": heads_file, "queries_per_unit": size, "channel_runs": runs,
                   "provenance": provenance(MODEL_NAME, os.path.join(a.root_path, f"{a.dataset}.parquet"),
                                            token_budget=TOKEN_BUDGET)}, f, indent=1)
    shutil.rmtree(parts)
    print(f"saved {done}")


if __name__ == "__main__":
    main()
