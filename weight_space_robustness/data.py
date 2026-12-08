"""Fashion-MNIST with fixed train / dev / val / test partitions, all kept as GPU tensors in raw [0,1] scale."""
from dataclasses import dataclass
import numpy as np, torch
from torchvision import datasets
from .config import ROOT

CLASSES = ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle-boot"]

@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor
    def __len__(self): return len(self.y)
    def head(self, n):
        return Split(self.x[:n], self.y[:n]) if n else self

@dataclass
class Splits:
    train: Split   # classifier training
    dev: Split     # LLM feedback / failure inspection (the ONLY labelled data the LLM tooling can touch)
    val: Split     # candidate selection by the harness (never shown to the LLM)
    test: Split    # final report only

def _load(root, train):
    ds = datasets.FashionMNIST(ROOT / root, train=train, download=True)
    return ds.data.float().div(255.).unsqueeze(1), ds.targets.long()

def load_splits(cfg, dev=None):
    dev = dev or torch.device("cpu")
    d = cfg["data"]
    x, y = _load(d["root"], True)
    xt, yt = _load(d["root"], False)
    perm = torch.from_numpy(np.random.RandomState(d["split_seed"]).permutation(len(y)))
    x, y = x[perm], y[perm]
    nd, nv = d["n_dev"], d["n_val"]
    mk = lambda a, b: Split(a.to(dev), b.to(dev))
    return Splits(train=mk(x[nd + nv:], y[nd + nv:]), dev=mk(x[:nd], y[:nd]),
                  val=mk(x[nd:nd + nv], y[nd:nd + nv]), test=mk(xt, yt))
