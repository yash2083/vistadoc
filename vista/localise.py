import copy
from itertools import combinations
from .checks import TAXES, amounts, run
from .normalise import money, number

SOLVABLE = ("taxable_value", "grand_total", *TAXES)
ARITH_CHECKS = {"K1", "K2", "K3", "K4", "K8"}


def _rs(p):
    return f"{p // 100}.{p % 100:02d}"


def _candidates(doc, field):
    """Values that would satisfy one of the sum rules. Used only to test solvability."""
    a = amounts(doc)
    items = doc.get("line_items") or []
    out = set()
    if field.startswith("line_items."):
        i = int(field.split(".")[1])
        q, p = number(items[i].get("qty")), money(items[i].get("unit_price"))
        if None not in (q, p):
            out.add(int(q * p))
        others = [money(it.get("amount")) for j, it in enumerate(items) if j != i]
        if None not in others and a["taxable_value"] is not None:
            out.add(a["taxable_value"] + a["discount"] - sum(others))
    else:
        parts = ("taxable_value", *TAXES, "cess", "other_charges", "round_off")
        if all(a[k] is not None for k in parts) and a["grand_total"] is not None:
            total = sum(a[k] for k in parts)
            if field == "grand_total":
                out.add(total)
            else:
                out.add(a["grand_total"] - total + a[field])
        if field == "taxable_value":
            m = [money(it.get("amount")) for it in items]
            if m and None not in m:
                out.add(sum(m) - a["discount"])
    return [v for v in out if v >= 0]


def _set(doc, field, paise):
    d = copy.deepcopy(doc)
    if field.startswith("line_items."):
        d["line_items"][int(field.split(".")[1])]["amount"] = _rs(paise)
    else:
        d[field] = _rs(paise)
    return d


def suspects(doc, words_line=None, max_size=2):
    """Smallest arithmetic field sets whose change clears K1-K4/K8. Never an answer to output."""
    bad = [c for c in run(doc, words_line) if c.status == "FAIL" and c.id.split(".")[0] in ARITH_CHECKS]
    if not bad:
        return []
    pool = sorted({
        f for c in bad for f in c.fields
        if f in SOLVABLE or f.startswith("line_items.")
    })
    for n in range(1, max_size + 1):
        found = []
        for combo in combinations(pool, n):
            frontier = [doc]
            for f in combo:
                frontier = [_set(d, f, v) for d in frontier for v in _candidates(d, f)]
            if any(
                all(c.status != "FAIL" for c in run(d, words_line) if c.id.split(".")[0] in ARITH_CHECKS)
                for d in frontier
            ):
                found.append(set(combo))
        if found:
            return found
    return []
