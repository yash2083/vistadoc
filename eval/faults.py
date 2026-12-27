import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vista.checks import run  # noqa: E402
from vista.decide import decide  # noqa: E402
from vista.normalise import ident, money, number  # noqa: E402


def rs(p):
    return f"{p // 100}.{p % 100:02d}"


def _bump(s):
    p = money(s)
    t = str(abs(p))
    new = int(str((int(t[0]) % 9) + 1) + t[1:])
    return rs(-new if p < 0 else new)


def _transpose(s):
    p = money(s)
    t = str(abs(p))
    if len(t) < 2:
        return _bump(s)
    # Swap first two distinct adjacent digits so the value actually changes.
    for i in range(len(t) - 1):
        if t[i] != t[i + 1]:
            swapped = t[:i] + t[i + 1] + t[i] + t[i + 2:]
            return rs(-int(swapped) if p < 0 else int(swapped))
    return _bump(s)


def _bump_gstin_char(g):
    ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    last = ALNUM[(ALNUM.index(g[-1]) + 1) % len(ALNUM)]
    return g[:-1] + last


def _valid_other_gstin(g):
    from stdnum.in_ import gstin
    ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    # Keep state code, shift first PAN digit (index 7), recompute valid check digit.
    stem = g[:7] + str((int(g[7]) + 1) % 10) + g[8:14]
    return next(stem + c for c in ALNUM if gstin.is_valid(stem + c))


def total_digit(d):
    d["grand_total"] = _bump(d["grand_total"])
    return "grand_total"


def total_transposed(d):
    d["grand_total"] = _transpose(d["grand_total"])
    return "grand_total"


def subtotal_as_total(d):
    d["grand_total"] = d["taxable_value"]
    return "grand_total"


def line_digit(d):
    d["line_items"][0]["amount"] = _bump(d["line_items"][0]["amount"])
    return "line_items.0"


def row_swap(d):
    if len(d["line_items"]) < 2:
        return "line_items.0"
    a, b = d["line_items"][:2]
    a["amount"], b["amount"] = b["amount"], a["amount"]
    return "line_items.0"


def consistent_tamper(d):
    """Scale every line, taxable, tax and grand_total consistently (tests W-WORDS / W-QR)."""
    if not d.get("line_items"):
        return "grand_total"
    for it in d["line_items"]:
        new_p = money(it["unit_price"]) + 1000
        it["unit_price"] = rs(new_p)
        it["amount"] = rs(int(number(it["qty"]) * new_p))
    taxable = sum(money(it["amount"]) for it in d["line_items"]) - money(d.get("discount") or 0)
    tax = sum(round(money(it["amount"]) * float(number(it["tax_rate"])) / 100) for it in d["line_items"])
    d["taxable_value"] = rs(taxable)
    if money(d.get("igst") or 0):
        d["igst"] = rs(tax)
        base_tax = tax
        rem = 0
    else:
        half = tax // 2
        d["cgst"], d["sgst"] = rs(half), rs(half)
        base_tax = 2 * half
        rem = tax - base_tax
    new_ro = money(d.get("round_off") or 0) + rem
    d["round_off"] = rs(new_ro) if (d.get("round_off") is not None or rem) else None
    d["grand_total"] = rs(taxable + base_tax + money(d.get("cess") or 0) + money(d.get("other_charges") or 0) + new_ro)
    return "grand_total"


def gstin_char(d):
    if d.get("seller_gstin"):
        d["seller_gstin"] = _bump_gstin_char(ident(d["seller_gstin"]))
    return "seller_gstin"


def valid_wrong_gstin(d):
    if d.get("seller_gstin"):
        d["seller_gstin"] = _valid_other_gstin(ident(d["seller_gstin"]))
    return "seller_gstin"


def invoice_no(d):
    d["invoice_number"] = f"{d['invoice_number']}7"
    return "invoice_number"


def date_changed(d):
    s = d["invoice_date"]
    d["invoice_date"] = s[:-1] + ("2" if s[-1] != "2" else "3")
    return "invoice_date"


FAULTS = [
    total_digit, total_transposed, subtotal_as_total, line_digit, row_swap,
    consistent_tamper, gstin_char, valid_wrong_gstin, invoice_no, date_changed,
]


def run_faults(truths, qr_list=None):
    """truths: [(doc, words_line)]. Both reads get the same fault (systematic-error case).
    qr_list: optional parallel list of verified QR field dicts from original truth."""
    rows = {f.__name__: {"n": 0, "caught": 0, "by_reason": {}} for f in FAULTS}
    for idx, (doc, words) in enumerate(truths):
        qr = qr_list[idx] if qr_list else None
        for f in FAULTS:
            d = copy.deepcopy(doc)
            field = f(d)
            if d == doc:
                continue
            res = decide(d, d, run(d, words), qr=qr)[field]
            entry = rows[f.__name__]
            entry["n"] += 1
            if not res["accept"]:
                entry["caught"] += 1
                reason = ",".join(sorted(res["failed"])) or res["status"]
                entry["by_reason"][reason] = entry["by_reason"].get(reason, 0) + 1
    return rows


def main():
    ap = argparse.ArgumentParser(description="Run verifier fault testing (no GPU) on truth JSONs")
    ap.add_argument("--data-dir", default="data/dev")
    ap.add_argument("--out", default="results/faults.json")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    truths = []
    for p in sorted(data_dir.glob("*.json")):
        if p.name == "manifest.json":
            continue
        t = json.loads(p.read_text(encoding="utf-8"))
        truths.append((t, t.get("words_line")))
    matrix = run_faults(truths)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    print(f"Fault matrix ({len(truths)} truth docs) -> {out}")
    for name, v in matrix.items():
        pct = 100 * v["caught"] / v["n"] if v["n"] else 0
        print(f"  {name:20s} {v['caught']:3d}/{v['n']:<3d} ({pct:5.1f}%)  {v['by_reason']}")


if __name__ == "__main__":
    main()
