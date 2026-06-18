from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ECLengthMetrics:
    exact_match: float
    prefix_1_acc: float
    prefix_2_acc: float
    prefix_3_acc: float
    prefix_4_acc: float


def ec_prefixes(ec: str) -> list[str]:
    parts = [p for p in ec.split(".") if p]
    out = []
    cur = []
    for p in parts:
        cur.append(p)
        out.append(".".join(cur))
    return out


def compute_ec_level_metrics(preds: list[str], targets: list[str]) -> ECLengthMetrics:
    n = max(len(targets), 1)
    exact = sum(int(p == t) for p, t in zip(preds, targets)) / n
    p1 = sum(int(ec_prefixes(p)[:1] == ec_prefixes(t)[:1]) for p, t in zip(preds, targets)) / n
    p2 = sum(int(ec_prefixes(p)[:2] == ec_prefixes(t)[:2]) for p, t in zip(preds, targets)) / n
    p3 = sum(int(ec_prefixes(p)[:3] == ec_prefixes(t)[:3]) for p, t in zip(preds, targets)) / n
    p4 = sum(int(ec_prefixes(p)[:4] == ec_prefixes(t)[:4]) for p, t in zip(preds, targets)) / n
    return ECLengthMetrics(exact_match=exact, prefix_1_acc=p1, prefix_2_acc=p2, prefix_3_acc=p3, prefix_4_acc=p4)
