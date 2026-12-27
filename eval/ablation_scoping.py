"""Post-freeze ablation: sub-attribute (field-typed) witness scoping (#2).

Does NOT modify frozen `vista/decide.py` or frozen `results/*_eval.json`.

In the frozen evaluator, `line_items.i` bundles free-text `description` with
numeric `(qty, unit_price, tax_rate, amount)`, so `W-ARITH` implicitly vouched
for `description` even though arithmetic never constrains product names.

This ablation splits every line item into:
  - `line_items.i.numeric`     (qty, unit_price, tax_rate, amount) -> W-ARITH eligible
  - `line_items.i.description` (free text) -> NEVER W-ARITH eligible; AGREED at best

Usage:
  python eval/ablation_scoping.py
"""
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import bootstrap_ci, score  # noqa: E402
from vista.checks import OPTIONAL, TAXES, run  # noqa: E402
from vista.decide import HEADER, NON_CRITICAL, _norm_num, canon, decide  # noqa: E402
from vista.normalise import ident, money, words_to_paise  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
SPLITS = ("dev", "test_clean", "test_degraded", "hard", "qr_edited", "injection")


def _canon_num(it):
    return (_norm_num(it.get("qty")), money(it.get("unit_price")), _norm_num(it.get("tax_rate")), money(it.get("amount")))


def _canon_desc(it):
    return ident(it.get("description"))


def _score_split(dname: str, reader: CachedReader, n_boot: int = 2000):
    dpath = ROOT / "data" / dname
    pub = (dpath / "qr_public_key.pem").read_bytes() if (dpath / "qr_public_key.pem").exists() else None
    rows_strict, rows_bal, rows_num_only = [], [], []
    docs = 0

    for img in sorted(dpath.glob("*.png")):
        truth = json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))
        docs += 1
        r1 = parse_json(reader.ask(img, R1))
        w = reader.ask(img, R2)
        with tempfile.TemporaryDirectory() as tmp:
            r3 = parse_json(reader.ask(resized_copy(img, tmp, 0.85), R3, key_path=img, key_tag="scale=0.85"))
        _, qr = read_qr(img, pub) if pub else ("NONE", {})
        checks = run(r1, w)
        dec_strict = decide(r1, r3, checks, qr=qr, strict=True)
        dec_bal = decide(r1, r3, checks, qr=qr, strict=False)

        # Header fields behave identically.
        for f in HEADER:
            if (f in OPTIONAL or f in TAXES) and truth.get(f) is None:
                continue
            tv, v1 = canon(f, truth.get(f)), canon(f, r1.get(f))
            correct = (v1 == tv)
            crit = f not in NON_CRITICAL
            rec_s = {"doc": img.stem, "field": f, "accept": bool(dec_strict.get(f, {}).get("accept")), "correct": correct, "critical": crit}
            rec_b = {"doc": img.stem, "field": f, "accept": bool(dec_bal.get(f, {}).get("accept")), "correct": correct, "critical": crit}
            rows_strict.append(rec_s)
            rows_bal.append(rec_b)
            rows_num_only.append(rec_s)

        # Line items split into numeric (W-ARITH eligible) vs description (never W-ARITH eligible).
        t_items = truth.get("line_items") or []
        r1_items = r1.get("line_items") or []
        r3_items = r3.get("line_items") or []
        for i, tit in enumerate(t_items):
            li_key = f"line_items.{i}"
            d_li = dec_strict.get(li_key, {"status": "ABSTAIN", "accept": False, "witnesses": [], "failed": []})
            it1 = r1_items[i] if i < len(r1_items) else {}
            it3 = r3_items[i] if i < len(r3_items) else {}

            # Numeric sub-field: verified iff W-ARITH/W-QR witnesses pass, no failures, and R1==R3 numerically.
            nv_t, nv1, nv3 = _canon_num(tit), _canon_num(it1), _canon_num(it3)
            num_missing = nv1[-1] is None
            num_fail = bool(d_li["failed"])
            num_wit = [wt for wt in d_li["witnesses"] if wt in ("W-ARITH", "W-QR")]
            num_accept = (not num_missing) and (not num_fail) and (nv1 == nv3) and bool(num_wit)
            num_rec = {"doc": img.stem, "field": f"{li_key}.numeric", "accept": num_accept, "correct": nv1 == nv_t, "critical": True}
            rows_strict.append(num_rec)
            rows_bal.append(num_rec)
            rows_num_only.append(num_rec)

            # Description sub-field: never witnessed by arithmetic (AGREED at best).
            dv_t, dv1, dv3 = _canon_desc(tit), _canon_desc(it1), _canon_desc(it3)
            desc_agree = (dv1 is not None) and (dv1 == dv3)
            rows_strict.append({"doc": img.stem, "field": f"{li_key}.description", "accept": False, "correct": dv1 == dv_t, "critical": False})
            rows_bal.append({"doc": img.stem, "field": f"{li_key}.description", "accept": desc_agree, "correct": dv1 == dv_t, "critical": False})

    def _sum(rows):
        s = score(rows)
        lo, hi = bootstrap_ci(rows, "silent_per_1000", n=n_boot) if rows else (None, None)
        s["silent_per_1000_ci95"] = [lo, hi]
        return s

    return {
        "docs": docs,
        "scoped_V_strict": _sum(rows_strict),
        "scoped_V_balanced": _sum(rows_bal),
        "numeric_and_ids_strict": _sum(rows_num_only),
    }


def _words_spacing_note():
    cont = json.loads((ROOT / "results" / "contamination.json").read_text(encoding="utf-8"))
    counts = {"faithful": 0, "contaminated": 0, "other_error": 0, "n": 0}
    for d in cont["details"]:
        t = json.loads((ROOT / "data" / "words_mismatch" / f"{d['doc']}.json").read_text(encoding="utf-8"))
        # Only normalise missing whitespace after currency word "Rupees"/"Rupee".
        fixed = re.sub(r"(?i)^(rupees)(?=[a-z])", r"\1 ", d["r2"].strip())
        fixed = re.sub(r"(?i)^(rupee)(?!s)(?=[a-z])", r"\1 ", fixed)
        exp_w = words_to_paise(t["words_line"])
        fake_d = money(t["grand_total"])
        try:
            got = words_to_paise(fixed)
            lbl = "faithful" if got == exp_w else ("contaminated" if got == fake_d else "other_error")
        except ValueError:
            lbl = "other_error"
        counts[lbl] += 1
        counts["n"] += 1
    return counts


def main():
    reader = CachedReader(ROOT / "outputs" / "cache", REV)
    out = {"label": "POST-FREEZE ABLATION (frozen results/*_eval.json untouched)", "splits": {}}
    print("Post-freeze ablation: sub-attribute witness scoping (description never certified by W-ARITH)")
    print(f"  {'Split':14s} {'Frozen V-s':>10s} {'Scoped V-s':>10s} {'Cov%':>7s} {'Num+ID V-s':>11s} {'Scoped V-b':>10s} {'BalCov%':>8s}")
    for sp in SPLITS:
        res = _score_split(sp, reader)
        fname = "dev_eval.json" if sp == "dev" else (f"{sp}_eval.json")
        frozen = json.loads((ROOT / "results" / fname).read_text(encoding="utf-8"))["overall"]["V-strict"]["silent_per_1000"]
        res["frozen_V_strict_silent_per_1000"] = frozen
        out["splits"][sp] = res
        ss, sb, sn = res["scoped_V_strict"], res["scoped_V_balanced"], res["numeric_and_ids_strict"]
        print(
            f"  {sp:14s} {frozen:10.2f} {ss['silent_per_1000']:10.2f} {100*ss['coverage']:6.1f}% "
            f"{sn['silent_per_1000']:11.2f} {sb['silent_per_1000']:10.2f} {100*sb['coverage']:7.1f}%"
        )

    out["words_spacing_note"] = {
        "note": "Post-freeze regex separating 'RupeesOne' -> 'Rupees One' before parsing",
        "counts": _words_spacing_note(),
    }
    print("\nWords-spacing note:", out["words_spacing_note"]["counts"])
    dst = ROOT / "results" / "ablation_scoping.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {dst}")


if __name__ == "__main__":
    main()
