import subprocess

import recsyscore as m


def test_cli():
    assert "1.0.0" in subprocess.check_output(["recsyscore", "--version"], text=True)


import numpy as np
import pytest


def sample():
    return dict(
        user=[1, 1, 2, 2, 3, 3],
        item=[1, 2, 2, 3, 1, 3],
        value=[5, 2, 3, 4, 3, 4],
        timestamp=list(range(6)),
    )


@pytest.mark.parametrize(
    "method", ["pop", "user", "item", "mf", "als", "bpr", "content", "hybrid"]
)
def test_model(method, tmp_path):
    p = str(tmp_path / "model")
    meta = {str(i): {"category": "book"} for i in range(1, 5)}
    model = m.Recommender(method).fit(sample(), meta)
    assert model.x.nnz == 6 and not set(model.recommend(1)) & {"1", "2"}
    assert model.recommend(99, 1) == ["1"]
    assert model.recommend(1, candidates=[4]) == ["4"]
    model.save(p)
    assert m.load(p).recommend(1) == model.recommend(1)
    if method in ("mf", "bpr"):
        assert len(model.loss) == 3 and np.isfinite(model.loss).all()
    if method == "als":
        assert np.isfinite(model.p).all()
    m.Path(p).write_bytes(b"bad")
    with pytest.raises(ValueError):
        m.load(p)


def test_metric():
    v = m.metrics(["b", "a"], {"a"}, 2)
    assert v["map"] == v["mrr"] == v["precision"] == 0.5 and v["recall"] == 1


def test_split():
    d = sample()
    d["timestamp"] = [1, 2, 3, 4, 5, 6]
    a, b, c = m.split(d)
    assert a.timestamp.max() < c.timestamp.min()
    assert sum(map(len, (a, b, c))) == 6
    assert m.negative({0, 1}, 3, np.random.default_rng(3)) == 2


def test_file(tmp_path):
    p = str(tmp_path / "x.csv")
    m.pd.DataFrame(sample()).to_csv(p, index=False)
    assert m.inspect(p)["events"] == 6
