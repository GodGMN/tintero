"""Compare the full next-token distributions from two logits.cpp runs on identical tokens."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, native):
    if reference.shape != native.shape or not len(reference):
        raise ValueError("expected the same nonzero number of rows")
    for x, y in zip(reference, native):
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("nonfinite logits")
        x = x.astype(np.float64)
        y = y.astype(np.float64)
        x -= x.max()
        y -= y.max()
        x -= np.log(np.exp(x).sum())
        y -= np.log(np.exp(y).sum())
        winner = y.argmax()
        yield dict(top1=int(x.argmax() == winner), top5=int(winner in np.argpartition(x, -5)[-5:]),
                   kl=float(np.dot(np.exp(x), x-y)), regret=float(x.max()-x[winner]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    rows = list(compare(*(np.memmap(path, dtype="<f4", mode="r").reshape(-1, 262144)
                          for path in (args.reference, args.native))))
    print(json.dumps({"rows": len(rows), "mean": {k: np.mean([r[k] for r in rows]) for k in rows[0]},
                      "max_kl": max(r["kl"] for r in rows)}))
