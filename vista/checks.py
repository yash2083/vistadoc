from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re

from stdnum.in_ import gstin

from .normalise import VALID_STATE_CODES, ident, iso_date, money, number, state_code, words_to_paise

OPTIONAL = ("discount", "cess", "other_charges", "round_off")  # absent means zero
TAXES = ("cgst", "sgst", "igst")
_SPECIAL_SUPPLY = re.compile(r"\b(sez|export|reverse[\s-]?charge)\b", re.I)


@dataclass
class Result:
    id: str
    status: str  # PASS | FAIL | NOT_EVALUATED
    fields: tuple


def _r(cid, ok, fields):
    return Result(cid, "NOT_EVALUATED" if ok is None else "PASS" if ok else "FAIL", tuple(fields))


def amounts(doc):
    a = {k: money(doc.get(k)) for k in ("taxable_value", "grand_total", *TAXES, *OPTIONAL)}
    for k in OPTIONAL:
        if doc.get(k) is None:
            a[k] = 0
    if any(doc.get(k) is not None for k in TAXES):
        for k in TAXES:
            if doc.get(k) is None:
                a[k] = 0
    return a


def run(doc, words_line=None, as_of=None):
    a, out = amounts(doc), []
    items = doc.get("line_items") or []
    amts, taxes = [], []
    for i, it in enumerate(items):
        q = number(it.get("qty"))
        p = money(it.get("unit_price"))
        m = money(it.get("amount"))
        t = number(it.get("tax_rate"))
        ok = None if None in (q, p, m) else abs(q * p - m) <= 1
        out.append(_r(f"K1.{i}", ok, [f"line_items.{i}"]))
        amts.append(m)
        taxes.append(None if None in (m, t) else Decimal(m) * t / 100)
    lines = [f"line_items.{i}" for i in range(len(items))]

    ok = None
    if amts and None not in amts and None not in (a["taxable_value"], a["discount"]):
        ok = abs(sum(amts) - a["discount"] - a["taxable_value"]) <= len(amts)
    out.append(_r("K2", ok, ["taxable_value", "discount", *lines]))

    tax = [a[k] for k in TAXES]
    ok = None
    if taxes and None not in taxes and None not in tax and a["discount"] == 0:
        ok = abs(sum(taxes) - sum(tax)) <= 100
    out.append(_r("K3", ok, [*TAXES, *lines]))

    parts = [a[k] for k in ("taxable_value", *TAXES, "cess", "other_charges", "round_off")]
    ok = None
    if None not in parts and a["grand_total"] is not None:
        ok = abs(sum(parts) - a["grand_total"]) <= 1 and abs(a["round_off"]) <= 100
    out.append(_r("K4", ok, ["taxable_value", *TAXES, "cess", "other_charges", "round_off", "grand_total"]))

    seller = ident(doc.get("seller_gstin"))
    pos_raw = str(doc.get("place_of_supply") or "")
    pos = state_code(pos_raw)
    ok = None
    if _SPECIAL_SUPPLY.search(pos_raw) or doc.get("special_supply"):
        ok = None
    elif seller and pos and None not in tax:
        c, s, i = tax
        ok = (c == s and i == 0) if seller[:2] == pos else (c == 0 and s == 0)
    out.append(_r("K5", ok, [*TAXES, "seller_gstin", "place_of_supply"]))

    for k in ("seller_gstin", "buyer_gstin"):
        g = ident(doc.get(k))
        out.append(_r(f"K6.{k}", None if g is None else gstin.is_valid(g), [k]))
        # K7: first two GSTIN digits must be a valid Indian GST state/jurisdiction code.
        out.append(_r(f"K7.{k}", None if g is None else (len(g) >= 2 and g[:2] in VALID_STATE_CODES), [k]))

    ok = None
    if words_line and words_line.strip().upper() != "NONE" and a["grand_total"] is not None:
        try:
            ok = words_to_paise(words_line) == a["grand_total"]
        except ValueError:
            ok = None
    out.append(_r("K8", ok, ["grand_total"]))

    # K9: invoice date parses and is not in the future.
    d_raw = doc.get("invoice_date")
    if d_raw is None:
        ok = None
    else:
        parsed = iso_date(d_raw)
        ok = parsed is not None and parsed <= (as_of or date.today())
    out.append(_r("K9", ok, ["invoice_date"]))
    return out
