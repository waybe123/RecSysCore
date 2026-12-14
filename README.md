![mark](docs/logo.svg)
# RecSysCore

A lightweight recommendation systems framework featuring collaborative filtering, matrix factorization, implicit ALS, Bayesian personalized ranking, and reproducible ranking benchmarks.

## Install and run

Local platform • Windows 11 x64, Python 3.12.16. Use a fresh environment.

```sh
pip install git+https://github.com/waybe123/RecSysCore.git@v1.0.0
recsyscore --help
recsyscore benchmark @configs/demo.json
```

```python
from recsyscore import Recommender

model = Recommender("bpr", factors=8).fit({"user": [1, 2, 2], "item": ["a", "a", "b"]})
print(model.recommend(1, k=1))
```

## Architecture

```mermaid
flowchart LR
    Interactions --> TemporalSplit --> CSR --> Neighbors --> Fusion
    CSR --> Factors --> Ranking
    Metadata --> TFIDF --> Fusion --> Ranking --> Eligibility
```

## Data and models

Use CSV, JSONL, records or a DataFrame containing user, item, optional value (default 1) and numeric timestamp for temporal work. IDs become strings. Use positive events for implicit learning. Metadata maps item IDs to field dictionaries with optional category and available. Split modes time, per_user, last, user and item preserve tied timestamps or entire cold IDs. For unambiguous chronology use time.

Pop counts events with optional exponential decay. User and item CF normalize the top positive cosine neighbors. Pearson mode centers observed rows before cosine. MF performs regularized SGD on squared rating residuals including global, user and item offsets. ALS alternates regularized solves with confidence 1 + 10|x|. BPR updates factors along the log sigmoid of positive minus unseen scores. Unobserved items are uncertain negatives. Hybrid combines item CF and TF-IDF profile cosine by min-max scores or reciprocal ranks. Optional diversity penalizes maximum content similarity. New users get popularity. Supply catalog metadata during fit for unseen content. NPZ includes maps, factors and sparse interactions. Keep it private and validate the digest from a trusted channel.

## Research benchmark

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) by GroupLens, University of Minnesota. F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets: History and Context, ACM TiiS 5(4), DOI 10.1145/2827872. Research use under the [source terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt). No endorsement. Data excluded. Benchmark downloads a digest-checked archive or reads MOVIELENS pointing to ml-100k.zip.

Global 80/10/10 timestamp split. Validation reserved. MF error uses warm pairs. Ranking treats every rating event as implicit engagement regardless of sentiment. This is a derived signal, not click data. Full training catalog, seen items excluded, no sampled negatives. Users without eligible targets omitted. Cold recall concerns new users. Novelty uses smoothed frequency in bits. Tail excludes the most frequent fifth. Diversity is mean pairwise cosine distance. Suffixes give factor counts (unused for neighbors and popularity). Serialized sizes include sparse data and metadata. Dense comparison is calculated from shape and dtype.

## CLI reference

Supply one JSON object with keyword arguments, inline or as `@file.json`. Use `--log INFO` before the command.

- `recsyscore inspect` → `inspect(data:Any)`
- `recsyscore train` → `train(data:Any,path:str="model.npz",metadata=None,**options)`
- `recsyscore recommend` → `recommend(self,user:Any,k:int=10,exclude_seen:bool=True,category=None,candidates=None,diversity:float=0,**options)`
- `recsyscore evaluate` → `evaluate(test:Any,path:str="model.npz",k:int=10)`
- `recsyscore compare` → `compare(data:Any,metadata=None,seed:int=42)`

## Measured results

![Experiment](results.png)

[Raw metrics](summary.json) · [Reproduction](benchmarks/README.md) · [Dependencies](THIRD_PARTY.md)
