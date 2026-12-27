"""External evaluation on CORD-v2 test receipts (CC BY 4.0).

CORD-v2 has Indonesian receipts with NO GSTIN, NO invoice number/date,
NO amount-in-words line, and NO signed QR. This tests generalisation of
VISTA-Doc's arithmetic witness (W-ARITH), self-agreement (B2), and
abstention on real photographed receipts — never GST rules.

Usage:
  python eval/evaluate_cord.py --cached --revision 02bef1fe7f87ee19288aacca852a7314567e3d96 --out results/cord_v2_eval.json
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.prepare_cord import parse_idr  # noqa: E402
from eval.metrics import bootstrap_ci, score  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

CORD_KEYS = "items (list of name, amount), subtotal, discount, service_charge, tax, grand_total"
R1_CORD = (
    f"Extract this receipt as JSON with exactly these keys:\n{CORD_KEYS}.\n"
    "Copy numeric values as printed in Indonesian Rupiah. Use null if a field "
    "is not visible or not present. Do not calculate. Return JSON only."
)
R3_CORD = (
    "Read the line items and totals block at the bottom of this receipt. "
    f"Return JSON with exactly these keys:\n{CORD_KEYS}.\n"
    "Copy numeric values as printed. Use null for anything absent or unreadable. Return JSON only."
)

FIELDS = ("subtotal", "discount", "service_charge", "tax", "grand_total")
GATES = ("B0", "B1", "B2", "B3", "V-strict")


def _norm_doc(raw):
    out = {k: parse_idr(raw.get(k)) for k in FIELDS}
    items = raw.get("items") or []
    amts = []
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict):
                a = parse_idr(it.get("amount"))
                if a is not None:
                    amts.append(a)
    out["item_amounts"] = amts
    return out


def cord_checks(doc):
    """Run receipt arithmetic constraints C1 (item sum) and C2 (totals reconciliation)."""
    res = {}
    items = doc["item_amounts"]
    sub = doc["subtotal"]
    disc = abs(doc["discount"]) if doc["discount"] is not None else 0
    svc = doc["service_charge"] or 0
    tax = doc["tax"] or 0
    gt = doc["grand_total"]

    # C1: sum(item amounts) matches subtotal (or grand_total if no subtotal/tax/service/discount)
    if items and sub is not None:
        ok = abs(sum(items) - sub) <= 10
        res["C1"] = ("PASS" if ok else "FAIL", {"subtotal"})
    elif items and gt is not None and disc == 0 and svc == 0 and tax == 0:
        ok = abs(sum(items) - gt) <= 10
        res["C1"] = ("PASS" if ok else "FAIL", {"grand_total"})
    else:
        res["C1"] = ("NOT_EVALUATED", set())

    # C2: subtotal - discount + service + tax == grand_total
    # (Tolerance 100 IDR for rounding on Indonesian receipts.)
    if sub is not None and gt is not None:
        rhs_excl = sub - disc + svc + tax
        if abs(rhs_excl - gt) <= 100:
            fields = {"subtotal", "grand_total"}
            if doc["discount"] is not None:
                fields.add("discount")
            if doc["service_charge"] is not None:
                fields.add("service_charge")
            if doc["tax"] is not None:
                fields.add("tax")
            res["C2"] = ("PASS", fields)
        else:
            fields = {"subtotal", "grand_total"}
            if doc["discount"] is not None:
                fields.add("discount")
            if doc["service_charge"] is not None:
                fields.add("service_charge")
            if doc["tax"] is not None:
                fields.add("tax")
            res["C2"] = ("FAIL", fields)
    else:
        res["C2"] = ("NOT_EVALUATED", set())

    return res


def evaluate_cord(img_dir, meta_dir, reader, n_boot=2000):
    idir = Path(img_dir)
    truths = json.loads((Path(meta_dir) / "truth.json").read_text(encoding="utf-8"))
    rows = {g: [] for g in GATES}
    parse_ok = 0

    for t in truths:
        img_path = idir / t["image_file"]
        raw1 = parse_json(reader.ask(img_path, R1_CORD))
        with tempfile.TemporaryDirectory() as tmp:
            raw3 = parse_json(
                reader.ask(resized_copy(img_path, tmp, 0.85), R3_CORD, key_path=img_path, key_tag="scale=0.85")
            )
        if raw1:
            parse_ok += 1
        d1, d3 = _norm_doc(raw1), _norm_doc(raw3)
        checks = cord_checks(d1)

        # Score exact truth fields present on this receipt (consistent field list across all gates).
        scored_fields = [f for f in FIELDS if t.get(f) is not None]
        for f in scored_fields:
            tv = t[f]
            v1 = d1[f]
            v3 = d3[f]
            # Compare discount by magnitude (CORD mixes '-' and unsigned strings)
            if f == "discount" and v1 is not None and tv is not None:
                correct = abs(v1) == abs(tv)
                agree = v3 is not None and abs(v1) == abs(v3)
            else:
                correct = (v1 == tv)
                agree = (v1 is not None and v1 == v3)

            failed = any(st == "FAIL" and f in fs for st, fs in checks.values())
            witnessed = any(st == "PASS" and f in fs for st, fs in checks.values())
            not_null = v1 is not None

            accepts = {
                "B0": True,
                "B1": not_null,
                "B2": agree,
                "B3": agree and not failed,
                "V-strict": agree and not failed and witnessed,
            }
            for g, acc in accepts.items():
                rows[g].append({
                    "doc": t["id"],
                    "field": f,
                    "accept": bool(acc),
                    "correct": bool(correct),
                    "critical": f in ("grand_total", "subtotal"),
                })

    summary = {}
    for g, rs in rows.items():
        s = score(rs)
        lo, hi = bootstrap_ci(rs, "silent_per_1000", n=n_boot) if rs else (None, None)
        s["silent_per_1000_ci95"] = [lo, hi]
        summary[g] = s

    return {
        "dataset": "naver-clova-ix/cord-v2 (test, CC BY 4.0)",
        "docs": len(truths),
        "r1_parse_rate": parse_ok / len(truths) if truths else 0.0,
        "overall": summary,
    }


def print_table(report):
    print(f"\nCORD-v2 Test ({report['docs']} receipts | R1 parse rate: {100 * report['r1_parse_rate']:.1f}%)")
    print(f"  {'Gate':11s} {'Fields':>6s} {'Cov%':>6s} {'Rev%':>6s} {'AccAcc%':>8s} {'Silent/1k':>10s} {'95% CI':>17s} {'STP%':>6s} {'BadSTP%':>8s}")
    for g in GATES:
        s = report["overall"][g]
        lo, hi = s["silent_per_1000_ci95"]
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "n/a"
        aa = f"{100 * s['accepted_accuracy']:.2f}" if s["accepted_accuracy"] is not None else "n/a"
        bs = f"{100 * s['bad_stp_rate']:.2f}" if s["bad_stp_rate"] is not None else "n/a"
        print(
            f"  {g:11s} {s['fields']:6d} {100 * s['coverage']:6.1f} {100 * s['review_share']:6.1f} "
            f"{aa:>8s} {s['silent_per_1000']:10.2f} {ci:>17s} {100 * s['stp_rate']:6.1f} {bs:>8s}"
        )


def main():
    ap = argparse.ArgumentParser(description="Evaluate VISTA-Doc arithmetic gating on CORD-v2 test receipts")
    ap.add_argument("--img-dir", default="outputs/tmp/cord_v2")
    ap.add_argument("--meta-dir", default="data/cord_v2")
    ap.add_argument("--cache-dir", default="outputs/cache")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/cord_v2_eval.json")
    args = ap.parse_args()
    reader = CachedReader(args.cache_dir, args.revision)
    rep = evaluate_cord(args.img_dir, args.meta_dir, reader, n_boot=args.n_boot)
    print_table(rep)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
