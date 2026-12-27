from .checks import OPTIONAL, TAXES, amounts
from .normalise import ident, iso_date, money, number, state_code

HEADER = (
    "seller_name", "seller_gstin", "buyer_gstin", "invoice_number", "invoice_date",
    "place_of_supply", "taxable_value", *TAXES, *OPTIONAL, "grand_total",
)
MONEY = ("taxable_value", "grand_total", *TAXES, *OPTIONAL)
NON_CRITICAL = {"seller_name", "place_of_supply"}
WITNESS = {
    "K1": "W-ARITH", "K2": "W-ARITH", "K3": "W-ARITH", "K4": "W-ARITH",
    "K6": "W-CHECK", "K8": "W-WORDS",
}


def canon(field, v):
    if v is None:
        return None
    if field in MONEY:
        return money(v)
    if field == "invoice_date":
        d = iso_date(v)
        return d.isoformat() if d else ident(v)
    if field == "place_of_supply":
        return state_code(v) or ident(v)
    return ident(v)


def _norm_num(v):
    n = number(v)
    return n if n is not None else ident(v)


def canon_line(it):
    return (
        ident(it.get("description")),
        _norm_num(it.get("qty")),
        money(it.get("unit_price")),
        _norm_num(it.get("tax_rate")),
        money(it.get("amount")),
    )


def decide(r1, r3, results, qr=None, strict=True):
    """r1, r3: parsed JSON reads. qr: {field: value} from a VERIFIED signature only."""
    out, qr = {}, qr or {}
    a = amounts(r1)
    items1, items3 = r1.get("line_items") or [], r3.get("line_items") or []
    names = [*HEADER, *(f"line_items.{i}" for i in range(len(items1)))]
    for f in names:
        if f.startswith("line_items."):
            i = int(f.split(".")[1])
            v1 = canon_line(items1[i])
            v3 = canon_line(items3[i]) if i < len(items3) else None
            missing = v1[-1] is None
        else:
            raw1, raw3 = r1.get(f), r3.get(f)
            # not applicable: an optional charge or unused tax head that neither read reports
            if raw1 is None and raw3 is None and (f in OPTIONAL or (f in TAXES and a[f] == 0)):
                continue
            v1, v3 = canon(f, raw1), canon(f, raw3)
            missing = v1 is None
        mine = [c for c in results if f in c.fields]
        failed = [c.id for c in mine if c.status == "FAIL"]
        wit = sorted({
            WITNESS[c.id.split(".")[0]] for c in mine
            if c.status == "PASS" and c.id.split(".")[0] in WITNESS
        })
        if f in qr:
            if canon(f, qr[f]) == v1:
                wit.append("W-QR")
            else:
                failed.append("QR")
        if missing:
            status = "ABSTAIN"
        elif failed or v1 != v3:
            status = "REVIEW"
        elif wit:
            status = "VERIFIED"
        else:
            status = "AGREED"
        ok = status == "VERIFIED" or (status == "AGREED" and not strict and f in NON_CRITICAL)
        action = "accept" if ok else "abstain" if status == "ABSTAIN" else "review"
        out[f] = {"status": status, "action": action, "accept": ok, "witnesses": wit, "failed": failed}
    return out
