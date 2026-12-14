import argparse
import hashlib
import io
import json
import logging
import os
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


def frame(data: Any) -> pd.DataFrame:
    if isinstance(data, str):
        if data.endswith(".jsonl"):
            data = pd.read_json(data, lines=True)
        elif data.endswith(".parquet"):
            data = pd.read_parquet(data)
        else:
            data = pd.read_csv(data)
    d = pd.DataFrame(data).copy()
    if not {"user", "item"} <= set(d) or d[["user", "item"]].isna().any().any():
        raise ValueError("Need user and item IDs")
    for k in ["user", "item"]:
        d[k] = d[k].astype(str)
    if "value" not in d:
        d["value"] = 1.0
    return d


def inspect(data: Any) -> dict:
    d = frame(data)
    return dict(users=d.user.nunique(), items=d.item.nunique(), events=len(d))


def split(data: Any, mode: str = "time", seed: int = 42) -> tuple:
    d = frame(data)
    if mode in ("user", "item"):
        ids = np.random.default_rng(seed).permutation(d[mode].unique())
        return tuple(
            d[d[mode].isin(p)]
            for p in np.split(ids, [int(0.8 * len(ids)), int(0.9 * len(ids))])
        )
    d = d.sort_values("timestamp", kind="stable")
    if mode == "time":
        a, b = d.timestamp.quantile([0.8, 0.9])
        return (
            d[d.timestamp < a],
            d[(d.timestamp >= a) & (d.timestamp < b)],
            d[d.timestamp >= b],
        )
    group = d.groupby("user").timestamp
    if mode == "last":
        rank = group.rank(ascending=False, method="dense")
        return d[rank > 2], d[rank == 2], d[rank == 1]
    if mode != "per_user":
        raise ValueError(mode)
    rank = group.rank(pct=True, method="max")
    return d[rank <= 0.8], d[(rank > 0.8) & (rank <= 0.9)], d[rank > 0.9]


def neighbors(x: csr_matrix, k: int, pearson: bool = False) -> csr_matrix:
    x = x.astype(float).tocsr()
    if pearson:
        x.data -= np.repeat(x.sum(axis=1).A1 / np.maximum(x.getnnz(1), 1), x.getnnz(1))
    x = normalize(x)
    rows = []
    cols = []
    vals = []
    for start in range(0, x.shape[0], 64):
        sim = (x[start : start + 64] @ x.T).tocsr()
        for j in range(sim.shape[0]):
            row = sim.getrow(j)
            keep = np.where((row.indices != start + j) & (row.data > 0))[0]
            top = keep[np.argsort(-row.data[keep])[:k]]
            rows.extend([start + j] * len(top))
            cols.extend(row.indices[top])
            vals.extend(row.data[top])
    return normalize(
        csr_matrix((vals, (rows, cols)), shape=(x.shape[0],) * 2), norm="l1"
    )


def update(x, y, reg):
    base = y.T @ y + reg * np.eye(y.shape[1])
    out = []
    for j in range(x.shape[0]):
        a, b = x.indptr[j : j + 2]
        z = y[x.indices[a:b]]
        strength = 10 * np.abs(x.data[a:b])
        out.append(np.linalg.solve(base + (z.T * strength) @ z, z.T @ (1 + strength)))
    return np.asarray(out)


def negative(seen: set, n: int, r: Any) -> int:
    if len(seen) >= n:
        raise ValueError("No remaining items")
    j = int(r.integers(n))
    while j in seen:
        j = int(r.integers(n))
    return j


class Recommender:
    def __init__(
        self,
        method: str = "bpr",
        factors: int = 12,
        epochs: int = 3,
        lr: float = 0.025,
        reg: float = 0.05,
        k: int = 30,
        seed: int = 42,
        pearson: bool = False,
        decay: float = 0,
    ):
        self.cfg = locals().copy()
        self.cfg.pop("self")
        self.method = method

    def fit(self, data: Any, metadata=None):
        d = frame(data)
        c = self.cfg
        r = np.random.default_rng(c["seed"])
        self.meta = {str(k): v for k, v in (metadata or {}).items()}
        self.users = sorted(d.user.unique())
        self.items = sorted(set(d.item) | set(self.meta))
        self.index()
        u = d.user.map(self.ui).to_numpy()
        i = d.item.map(self.ii).to_numpy()
        v = d.value.to_numpy(float)
        m, n = len(self.users), len(self.items)
        if not m or not np.isfinite(v).all():
            raise ValueError("Empty or nonfinite training data")
        self.x = csr_matrix((v, (u, i)), shape=(m, n))
        self.pop = np.bincount(
            i,
            weights=np.exp(c["decay"] * (d.timestamp - d.timestamp.max()))
            if c["decay"]
            else None,
            minlength=n,
        ).astype(float)
        self.mean = v.mean()
        self.bu = np.zeros(m)
        self.bi = np.zeros(n)
        self.loss = []
        self.p = r.normal(0, 0.08, (m, c["factors"]))
        self.q = r.normal(0, 0.08, (n, c["factors"]))
        s = self.method
        lr = c["lr"]
        reg = c["reg"]
        if s == "als":
            for _ in range(c["epochs"]):
                self.p = update(self.x, self.q, reg)
                self.q = update(self.x.T.tocsr(), self.p, reg)
        elif s in ("mf", "bpr"):
            seen = [set(self.x.getrow(a).indices) for a in range(m)]
            for _ in range(c["epochs"]):
                total = 0
                for idx in r.permutation(len(u)):
                    a, b = u[idx], i[idx]
                    p = self.p[a].copy()
                    q = self.q[b].copy()
                    if s == "mf":
                        err = v[idx] - self.mean - self.bu[a] - self.bi[b] - p @ q
                        self.bu[a] += lr * (err - reg * self.bu[a])
                        self.bi[b] += lr * (err - reg * self.bi[b])
                        total += err**2
                    else:
                        if len(seen[a]) == n:
                            continue
                        j = negative(seen[a], n, r)
                        q -= self.q[j]
                        gap = p @ q
                        err = expit(-gap)
                        total += np.logaddexp(0, -gap)
                        self.q[j] -= lr * (err * p + reg * self.q[j])
                    self.p[a] += lr * (err * q - reg * p)
                    self.q[b] += lr * (err * p - reg * self.q[b])
                self.loss.append(total / len(u))
        elif s not in ("pop", "user", "item", "content", "hybrid"):
            raise ValueError(s)
        self.prepare()
        return self

    def index(self):
        self.ui = {v: j for j, v in enumerate(self.users)}
        self.ii = {v: j for j, v in enumerate(self.items)}

    def prepare(self):
        if self.method in ("item", "user", "hybrid"):
            self.sim = neighbors(
                self.x if self.method == "user" else self.x.T,
                self.cfg["k"],
                self.cfg["pearson"],
            )
        if self.meta:
            self.text = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(
                [" ".join(map(str, self.meta.get(j, {}).values())) for j in self.items]
            )
        elif self.method in ("content", "hybrid"):
            raise ValueError("Metadata required")

    def scores(
        self, user: Any, weight: float = 0.6, fusion: str = "score"
    ) -> np.ndarray:
        a = self.ui.get(str(user))
        s = self.method
        if a is None or s == "pop":
            return self.pop.copy()
        row = self.x.getrow(a)
        if s in ("als", "bpr", "mf"):
            v = self.q @ self.p[a]
            return v + self.mean + self.bu[a] + self.bi if s == "mf" else v
        if s == "user":
            return (self.sim.getrow(a) @ self.x).toarray()[0]
        if s != "content":
            cf = (row @ self.sim.T).toarray()[0]
            if s == "item":
                return cf
        content = cosine_similarity(row @ self.text, self.text)[0]
        if s == "content":
            return content

        def norm(v):
            if fusion == "rank":
                from scipy.stats import rankdata

                return 1 / (60 + rankdata(-v))
            return (v - v.min()) / max(np.ptp(v), 1e-10)

        if not 0 <= weight <= 1:
            raise ValueError("Invalid fusion weight")
        return weight * norm(cf) + (1 - weight) * norm(content)

    def recommend(
        self,
        user: Any,
        k: int = 10,
        exclude_seen: bool = True,
        category=None,
        candidates=None,
        diversity: float = 0,
        **options,
    ) -> list:
        if k < 1:
            raise ValueError("Positive k required")
        scores = self.scores(user, **options)
        a = self.ui.get(str(user))
        if exclude_seen and a is not None:
            scores[self.x.getrow(a).indices] = -np.inf
        if candidates is not None:
            allowed = set(map(str, candidates))
            scores[
                [j for j, key in enumerate(self.items) if key not in allowed]
            ] = -np.inf
        if self.meta:
            for key, info in self.meta.items():
                if not info.get("available", True):
                    scores[self.ii[key]] = -np.inf
        if category is not None:
            scores[
                [
                    j
                    for j, key in enumerate(self.items)
                    if self.meta.get(key, {}).get("category") != category
                ]
            ] = -np.inf
        ids = []
        if diversity:
            if not self.meta:
                raise ValueError("Metadata required")
            original = scores.copy()
            penalty = np.zeros(len(scores))
            for _ in range(k):
                j = np.argmax(scores)
                if not np.isfinite(scores[j]):
                    break
                ids.append(j)
                original[j] = -np.inf
                penalty = np.maximum(
                    penalty, cosine_similarity(self.text[j], self.text)[0]
                )
                scores = original - diversity * penalty
        else:
            ids = [
                j
                for j in np.argsort(-scores, kind="stable")[:k]
                if np.isfinite(scores[j])
            ]
        return [self.items[j] for j in ids]

    def save(self, path: str) -> None:
        conf = dump(
            dict(
                version=1,
                cfg=self.cfg,
                users=self.users,
                items=self.items,
                meta=self.meta,
                mean=self.mean,
                loss=self.loss,
            )
        )
        with open(path, "wb") as f:
            np.savez_compressed(
                f,
                conf=conf,
                p=self.p,
                q=self.q,
                bu=self.bu,
                bi=self.bi,
                pop=self.pop,
                x=self.x.data,
                i=self.x.indices,
                u=self.x.indptr,
            )
        Path(path + ".sha256").write_text(
            hashlib.sha256(Path(path).read_bytes()).hexdigest()
        )


def load(path: str) -> Recommender:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != Path(path + ".sha256").read_text():
        raise ValueError("Digest mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        cfg = json.loads(f["conf"].item())
        if cfg.pop("version") != 1:
            raise ValueError("Unknown format")
        model = Recommender(**cfg.pop("cfg"))
        for k in ("items", "users", "meta", "mean", "loss"):
            setattr(model, k, cfg[k])
        for k in ("p", "q", "bu", "bi", "pop"):
            setattr(model, k, f[k])
        model.index()
        model.x = csr_matrix(
            (f["x"], f["i"], f["u"]), shape=(len(model.users), len(model.items))
        )
        model.prepare()
        return model


def train(data: Any, path: str = "model.npz", metadata=None, **options) -> dict:
    m = Recommender(**options).fit(data, metadata)
    m.save(path)
    return dict(loss=m.loss)


def recommend(user: Any, path: str = "model.npz", **options) -> list:
    return load(path).recommend(user, **options)


def metrics(ids: list, relevant: set, k: int) -> dict:
    hits = np.array([j in relevant for j in ids[:k]], float)
    idx = np.arange(1, len(hits) + 1)
    n = min(k, len(relevant))
    if not n:
        raise ValueError("Empty relevance set")
    return dict(
        precision=hits.sum() / k,
        recall=hits.sum() / len(relevant),
        ndcg=(hits / np.log2(idx + 1)).sum() / (1 / np.log2(np.arange(2, n + 2))).sum(),
        map=(hits * hits.cumsum() / idx).sum() / n,
        mrr=1 / (np.argmax(hits) + 1) if hits.any() else 0,
        hit=float(hits.any()),
    )


def rank(m, test, k=10, limit=None):
    rows = []
    times = []
    catalog = set()
    cold = []
    tail = set(np.argsort(-m.pop)[int(len(m.items) * 0.2) :])
    for user, part in frame(test).groupby("user"):
        rel = set(part.item) & m.ii.keys()
        if user in m.ui:
            rel -= {m.items[j] for j in m.x.getrow(m.ui[user]).indices}
        rel = {j for j in rel if m.meta.get(j, {}).get("available", True)}
        if not rel:
            continue
        start = time.perf_counter()
        ids = m.recommend(user, k)
        times.append(time.perf_counter() - start)
        row = metrics(ids, rel, k)
        ix = [m.ii[j] for j in ids]
        catalog.update(ix)
        row.update(
            novelty=-np.log2((m.pop[ix] + 1) / (m.pop.sum() + len(m.items))).mean(),
            popularity=m.pop[ix].mean(),
        )
        if m.meta and len(ix) > 1:
            row["diversity"] = (
                1 - cosine_similarity(m.text[ix])[np.triu_indices(len(ix), 1)].mean()
            )
        rows.append(row)
        if user not in m.ui:
            cold.append(row["recall"])
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No eligible test items")
    return dict(
        **pd.DataFrame(rows).mean().to_dict(),
        users=len(rows),
        cold_users=len(cold),
        cold_recall=np.mean(cold) if cold else None,
        coverage=len(catalog) / len(m.items),
        tail=len(catalog & tail) / max(len(tail), 1),
        p50=np.median(times),
        p95=np.percentile(times, 95),
        requests_s=1 / np.mean(times),
    )


def evaluate(test: Any, path: str = "model.npz", k: int = 10) -> dict:
    return rank(load(path), test, k)


def compare(data: Any, metadata=None, seed: int = 42) -> dict:
    train_set, val, test = split(data)
    out = {}
    for method in ["pop", "user", "item", "mf", "als", "bpr"] + (
        ["content", "hybrid"] if metadata else []
    ):
        for factors in [8, 16] if method in ("als", "bpr", "mf") else [8]:
            d = train_set.copy()
            if method != "mf":
                d["value"] = 1.0
            start = time.perf_counter()
            m = Recommender(method, factors, epochs=3, seed=seed).fit(d, metadata)
            elapsed = time.perf_counter() - start
            with tempfile.TemporaryDirectory() as tmp:
                path = tmp + "/m.npz"
                m.save(path)
                size = Path(path).stat().st_size
            info = dict(
                seconds=elapsed,
                bytes=size,
                loss=m.loss,
                ranking={str(k): rank(m, test, k) for k in [5, 10, 20]},
            )
            if method == "mf":
                errors = [
                    m.scores(u)[m.ii[j]] - v
                    for u, j, v in test[["user", "item", "value"]].itertuples(
                        index=False, name=None
                    )
                    if u in m.ui and j in m.ii
                ]
                info.update(
                    rmse=np.sqrt(np.mean(np.square(errors))),
                    mae=np.mean(np.abs(errors)),
                    ratings=len(errors),
                )
            out[method + str(factors)] = info
    return dict(
        seed=seed,
        results=out,
        sizes=[len(train_set), len(val), len(test)],
        csr_bytes=sum(v.nbytes for v in [m.x.data, m.x.indices, m.x.indptr]),
        dense_bytes=np.prod(m.x.shape) * m.x.dtype.itemsize,
    )


def benchmark(seed: int = 42) -> dict:
    path = os.environ.get("MOVIELENS")
    raw = (
        Path(path).read_bytes()
        if path
        else urllib.request.urlopen(
            "https://files.grouplens.org/datasets/movielens/ml-100k.zip", timeout=60
        ).read()
    )
    if (
        hashlib.sha256(raw).hexdigest()
        != "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    ):
        raise ValueError("Unexpected archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        d = pd.read_csv(
            z.open("ml-100k/u.data"),
            sep="\t",
            names=["user", "item", "value", "timestamp"],
        )
        items = pd.read_csv(
            z.open("ml-100k/u.item"), sep="|", encoding="latin1", header=None
        )
        known = set(split(d)[0].item)
        meta = {
            str(row[0]): dict(
                title=row[1],
                genres=" ".join("genre" + str(j) for j, v in enumerate(row[5:]) if v),
            )
            for row in items.itertuples(index=False, name=None)
            if str(row[0]) in known
        }
    out = compare(d, meta, seed)
    df = pd.DataFrame({k: v["ranking"]["10"] for k, v in out["results"].items()}).T
    df[["recall", "ndcg", "precision"]].plot.bar(
        figsize=(10, 5), rot=30, title="MovieLens 100K • full training catalog @10"
    )
    plt.tight_layout()
    plt.savefig("results.png")
    return out


def dump(x: Any) -> str:
    return json.dumps(
        x,
        default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
        indent=2,
        allow_nan=False,
    )


def main() -> None:
    commands = {
        "inspect": inspect,
        "train": train,
        "recommend": recommend,
        "evaluate": evaluate,
        "compare": compare,
        "benchmark": benchmark,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", action="version", version="1.0.0")
    parser.add_argument("--log", default="WARNING")
    parser.add_argument("command", choices=commands)
    parser.add_argument("options", nargs="?", default="{}")
    args = parser.parse_args()
    logging.basicConfig(level=args.log)
    logging.info("Running %s", args.command)
    opts = json.loads(
        Path(args.options[1:]).read_text()
        if args.options.startswith("@")
        else args.options
    )
    result = commands[args.command](**opts)
    if args.command == "benchmark":
        mem = psutil.Process().memory_info()
        result["process_MB"] = getattr(mem, "peak_wset", mem.rss) / 1e6
        Path("summary.json").write_text(dump(result))
    print(dump(result))
