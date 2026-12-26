"""Means with intervals over whole poses, and the tables."""
import numpy as np


def interval(groups, values, resamples=2000, seed=1):
    """95 % interval of the mean when whole `groups` are drawn again with replacement."""
    values = np.asarray(values, float)
    names = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    index = np.array([names[g] for g in groups])
    total = np.bincount(index, values)
    count = np.bincount(index)
    pick = np.random.default_rng(seed).integers(0, len(names), (resamples, len(names)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def within(keys, values):
    """Spread of `values` about the mean of their key, for keys seen three times or more."""
    seen = {}
    for k, v in zip(keys, values):
        seen.setdefault(k, []).append(v)
    seen = [np.array(v) for v in seen.values() if len(v) >= 3]
    if not seen:
        return float("nan")
    return float(np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in seen) / sum(len(v) - 1 for v in seen)))


def row(name, records, unit, wrong):
    """One line of a table: errors in mm times `unit`."""
    e = np.array([r["error"] for r in records]) * unit
    s = np.sqrt(np.mean([r["sigma"] ** 2 for r in records])) * unit
    a = np.sqrt(np.mean([r["allowed"] ** 2 for r in records])) * unit
    lo, hi = interval([(r["pose"]) for r in records], e)
    repeat = within([r["key"] for r in records], e)
    return [name, len(e), f"{e.mean():+.2f}", f"{lo:+.2f} to {hi:+.2f}", f"{e.std():.2f}", f"{repeat:.2f}",
            f"{s:.2f}", f"{s / e.std():.2f}", f"{s / repeat:.2f}", f"{a / repeat:.2f}", f"{np.abs(e).max():.1f}",
            int((np.abs(e) > wrong * unit).sum())]


HEAD = ["", "n", "mean", "95 %", "spread", "within one place", "stated", "/ spread", "/ within", "with allowance / within", "worst", "wrong"]


def table(rows, head=HEAD):
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)
