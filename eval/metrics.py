import random


def score(rows):
    """rows: dicts with doc, accept (bool), correct (bool), optional critical (bool)."""
    acc = [r for r in rows if r["accept"]]
    rev = [r for r in rows if not r["accept"]]
    silent = sum(not r["correct"] for r in acc)

    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    stp_docs = [
        d for d in by_doc.values()
        if all(r["accept"] for r in d if r.get("critical", True))
    ]
    bad_stp = sum(any(not r["correct"] for r in d if r.get("critical", True)) for d in stp_docs)

    cov = len(acc) / len(rows) if rows else 0.0
    risk = silent / len(acc) if acc else None
    return {
        "fields": len(rows),
        "docs": len(by_doc),
        "coverage": cov,
        "review_share": 1.0 - cov if rows else 0.0,
        "selective_risk": risk,
        "accepted_accuracy": (1.0 - risk) if risk is not None else None,
        "silent_per_1000": 1000 * silent / len(rows) if rows else 0.0,
        "stp_rate": len(stp_docs) / len(by_doc) if by_doc else 0.0,
        "bad_stp_rate": bad_stp / len(stp_docs) if stp_docs else None,
        "review_precision": sum(not r["correct"] for r in rev) / len(rev) if rev else None,
    }


def bootstrap_ci(rows, key="silent_per_1000", n=2000, seed=0):
    """95% interval, resampling whole documents."""
    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    docs, rng = list(by_doc.values()), random.Random(seed)
    if not docs:
        return (None, None)
    vals = []
    for _ in range(n):
        v = score([r for d in rng.choices(docs, k=len(docs)) for r in d])[key]
        if v is not None:
            vals.append(v)
    if not vals:
        return (None, None)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[max(0, int(0.975 * len(vals)) - 1)]
